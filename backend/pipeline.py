"""A camera's photos -> animals with distance and map position.

  process(camera)   slow, once (cached): SpeciesNet + silhouette + Metric3D depth map per photo, in the background
  results(camera)   fast: distance and position of every animal with the current camera values
  point(...)        distance (and position) of one photo pixel
"""

import json
import math
import threading
from pathlib import Path

import cv2
import numpy as np

from backend import animal, depth, detect_species as ds
from backend.locate import REQUIRED, measure, ray, to_latlon

CACHE_VERSION = 4   # bump when the cached detection format changes
MIN_CONF = 0.3      # minimum detector confidence for an animal box
LOCK = threading.Lock()
JOBS: dict[str, dict] = {}
_species_model = None


def _speciesnet():
    global _species_model
    if _species_model is None:
        from speciesnet import DEFAULT_MODEL, SpeciesNet
        _species_model = SpeciesNet(DEFAULT_MODEL)
    return _species_model


def _cache(camera):
    run = ds.OUTPUTS / camera
    return run, run / "predictions.json"


def depth_file(camera, photo_name):
    return ds.OUTPUTS / camera / "m3d" / (Path(photo_name).stem + ".npy")


def process(camera: str, country: str | None):
    """Background job: every photo through SpeciesNet, the silhouette and Metric3D. Cached."""
    job = JOBS[camera] = {"stage": "starting", "done": 0, "total": 0, "error": None}

    def run():
        try:
            photos = ds.photos_of(camera)
            job["total"] = 2 * len(photos)  # detection + depth per photo
            run_dir, cache_file = _cache(camera)
            run_dir.mkdir(parents=True, exist_ok=True)
            cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
            if cache.get("version") != CACHE_VERSION or cache.get("country") != country:
                cache = {"version": CACHE_VERSION, "country": country, "photos": {}}
            strip = animal.strip_rows([str(p) for p in photos])
            with LOCK:
                job["stage"] = "loading models"
                model = _speciesnet()
                job["stage"] = "photos"
                for p in photos:
                    if p.name not in cache["photos"]:
                        pred = model.predict(filepaths=[str(p)], country=country)["predictions"][0]
                        img = cv2.imread(str(p))
                        dets = []
                        for d in pred.get("detections", []):
                            if d["label"] != "animal" or d["conf"] < MIN_CONF:
                                continue
                            sp = ds.species_of(d, country)
                            if sp is None:
                                continue
                            dets.append({"bbox": d["bbox"], "conf": round(d["conf"], 3), "species": sp[0],
                                         "shape": animal.shape(img, d["bbox"], strip)})
                        cache["photos"][p.name] = {"W": img.shape[1], "H": img.shape[0], "dets": dets}
                    job["done"] += 1
                job["stage"] = "depth"
                for p in photos:
                    depth.predict(str(p), depth_file(camera, p.name))
                    job["done"] += 1
            cache_file.write_text(json.dumps(cache))
            job["stage"] = "done"
        except Exception as e:  # shown in the UI
            job["stage"], job["error"] = "error", str(e)

    threading.Thread(target=run, daemon=True).start()
    return job


def processed(camera: str) -> bool:
    _, cache_file = _cache(camera)
    if not cache_file.exists() or json.loads(cache_file.read_text()).get("version") != CACHE_VERSION:
        return False
    return all(depth_file(camera, p.name).exists() for p in ds.photos_of(camera))


def results(camera: str, cam: dict) -> dict:
    """Distance of every detection from the depth over it; with a yaw also its map position.
    Every REQUIRED camera value must be given (checked by the caller)."""
    assert all(cam.get(k) is not None for k in REQUIRED)
    _, cache_file = _cache(camera)
    cache = json.loads(cache_file.read_text())
    out = []
    for p in ds.photos_of(camera):
        if (e := cache["photos"].get(p.name)) is None:
            continue
        W, H = e["W"], e["H"]
        f = focal(W, cam)
        dmap = np.load(depth_file(camera, p.name)).astype(np.float32)
        dets = []
        for d in e["dets"]:
            item = {k: d[k] for k in ("bbox", "conf", "species")}
            q = measure(d, W, H, f, dmap)
            if "why" in q:
                item["why"] = q["why"]
            else:
                item |= {"distance_m": round(q["distance_m"], 2), "sigma_range_m": round(q["sigma_range_m"], 2),
                         **{k: round(q[k], 2) for k in ("height_m", "length_m") if k in q}}
                if cam.get("heading") is not None:  # direction known: a circle at its spot
                    lat, lon, bearing = to_latlon(cam, q["right_m"], q["forward_m"])
                    sl = q["distance_m"] * math.radians(cam.get("heading_err") or 0)
                    item |= {"bearing_deg": round(bearing, 1), "lat": lat, "lon": lon,
                             "radius_m": round(math.hypot(q["body_m"], q["sigma_range_m"], sl), 2)}
                else:  # no yaw: a ring round the camera at this distance
                    item["radius_m"] = round(math.hypot(q["body_m"], q["sigma_range_m"]), 2)
            dets.append(item)
        out.append({"name": p.name, "url": f"/inputs/{camera}/photos/{p.name}", "time": p.stem[:19], "dets": dets})
    return {"camera": cam, "photos": out}


def focal(W, cam):
    """Focal length in pixels from the photo width and the horizontal field of view."""
    return (W / 2) / math.tan(math.radians(cam["hfov"]) / 2)


def point(camera: str, photo: str, u: float, v: float, cam: dict) -> dict:
    """A photo pixel (0-1) -> distance (median depth over 5x5 depth pixels); with a yaw also lat/lon."""
    _, cache_file = _cache(camera)
    e = json.loads(cache_file.read_text())["photos"][photo]
    W, H = e["W"], e["H"]
    f = focal(W, cam)
    dmap = np.load(depth_file(camera, photo)).astype(np.float32)
    h, w = dmap.shape
    r, c = int(v * h), int(u * w)
    z = float(np.median(dmap[max(0, r - 2):r + 3, max(0, c - 2):c + 3])) * f / 1000
    rx, ry = ray(u * W, v * H, W, H, f)
    out = {"distance_m": round(z * math.sqrt(1 + rx * rx + ry * ry), 2)}
    if cam.get("heading") is not None:
        lat, lon, bearing = to_latlon(cam, z * rx, z)
        out |= {"lat": lat, "lon": lon, "bearing_deg": round(bearing, 1)}
    return out
