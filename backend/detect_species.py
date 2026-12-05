"""Camera folders, and SpeciesNet detections -> one species each.

  inputs/<camera>/
    camera.json        position, optional FOV / yaw / country / aerial image
    photos/*.jpg       the camera's photos
  outputs/<camera>/
    predictions.json   detections + silhouette per photo (cache)
    m3d/*.npy          depth map per photo (cache)
    results.json       distances and positions

Species per detection: SpeciesNet's classifier top-5 scores, keeping only species its geofence allows in the
camera's country. Photos are handled one by one (no tracking across photos).
"""

import json
import os
from collections import defaultdict
from pathlib import Path

INPUTS = Path(os.environ.get("INPUTS_DIR", "inputs"))
OUTPUTS = Path(os.environ.get("OUTPUTS_DIR", "outputs"))


def cameras() -> list[str]:
    """Camera folders under inputs/ that have a camera.json and photos."""
    return sorted(d.name for d in INPUTS.iterdir() if (d / "camera.json").exists() and photos_of(d.name)) \
        if INPUTS.exists() else []


def photos_of(camera: str) -> list[Path]:
    return sorted((INPUTS / camera / "photos").glob("*.jpg"))


def short(label: str) -> str:
    """'uuid;mammalia;...;alces;alces;moose' -> 'moose'"""
    return label.split(";")[-1] or label


SURE_ANIMAL = 0.6  # detector confidence above which a box the classifier calls blank stays an animal
NOT_SPECIES = {"blank", "animal", "no cv result"}  # classifier outputs that name no animal
_geofence = None


def in_range(label: str, country: str | None) -> bool:
    """SpeciesNet's own geofence: False if the species is not known to occur in the country."""
    global _geofence
    if not country:
        return True
    from speciesnet.geofence_utils import should_geofence_animal_classification
    if _geofence is None:
        from speciesnet import DEFAULT_MODEL
        from speciesnet.utils import ModelInfo
        _geofence = json.loads(Path(ModelInfo(DEFAULT_MODEL).geofence).read_text())
    return not should_geofence_animal_classification(label, country, None, _geofence, True)


def class_scores(det: dict, country: str | None) -> tuple[dict[str, float], float]:
    """A detection's top-5 classifier scores per full label (only species in range of the country),
    and the score for 'blank' (classifier sees no animal in the box)."""
    score, blank = defaultdict(float), 0.0
    rc = det.get("raw_classifications") or {}
    for c, s in zip(rc.get("classes", []), rc.get("scores", [])):
        if short(c) == "blank":
            blank += s
        elif short(c) not in NOT_SPECIES and in_range(c, country):
            score[c] += s
    return score, blank


def species_of(det: dict, country: str | None) -> tuple[str, float] | None:
    """One detection -> (species, score): the classifier's best species in range of the country.
    Classifier sees no known animal: kept as 'animal' if the detector is sure, else None (false detection)."""
    sc, blank = class_scores(det, country)
    sp = max(sc, key=sc.get, default=None)
    if sp is None or sc[sp] < blank:
        return ("animal", det["conf"]) if det["conf"] >= SURE_ANIMAL else None
    return short(sp), round(sc[sp], 3)
