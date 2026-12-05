"""Web server: cameras in inputs/ -> processed photos -> animal positions on the map.

uv run uvicorn backend.app:app --port 8000

A camera is a folder inputs/<camera>/ with camera.json (position, optional FOV / yaw / aerial image) and
photos/*.jpg. Caches and results go to outputs/<camera>/.
  GET  /api/cameras           cameras and their camera.json
  PUT  /api/cameras/{name}    save install values from the page to camera.json
  POST /api/process/{name}    run the models on every photo once (background; GET for progress)
  POST /api/results           distances + positions with the camera values on the page (fast, no models)
  POST /api/point             distance (and position, with a yaw) of one photo pixel

Environment: INPUTS_DIR, OUTPUTS_DIR (data folders).
"""

import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import pipeline
from backend.detect_species import INPUTS, OUTPUTS, cameras, photos_of
from backend.locate import OPTIONAL, REQUIRED

INPUTS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)
# Horizontal field of view (deg) per camera model, as named in the photos' EXIF. Add a model here, or give
# "hfov" in camera.json, for other cameras.
SPEC_HFOV = {"HC600 HYPERFIRE": 42}  # Reconyx HC600 HyperFire spec sheet
INSTALL_KEYS = set(REQUIRED) | set(OPTIONAL) | {"country"}  # what the page may write to camera.json


def spec_hfov(img: str) -> float | None:
    """Spec-sheet field of view of the camera model named in the photo's EXIF, if known."""
    from PIL import Image
    model = (Image.open(img).getexif().get(272) or "").replace("\x00", "").strip()
    return SPEC_HFOV.get(model.upper())


def country_of(lat, lon) -> str | None:
    """ISO3 country of a GPS point, offline (nearest town, GeoNames). Near a border it can pick the
    neighbour, so a country given in camera.json always wins."""
    if lat is None or lon is None:
        return None
    import reverse_geocoder
    from iso3166 import countries_by_alpha2
    cc = reverse_geocoder.search((lat, lon), mode=1, verbose=False)[0]["cc"]
    return countries_by_alpha2[cc].alpha3 if cc in countries_by_alpha2 else None


def with_country(cam: dict) -> dict:
    """Country for the species filter: camera.json's, else from GPS."""
    if cam.get("country") or not (c := country_of(cam.get("lat"), cam.get("lon"))):
        return cam
    return cam | {"country": c}


def with_fov(name: str, cam: dict) -> dict:
    """Field of view from the camera model in the photos' EXIF (spec sheet) when camera.json has none."""
    if cam.get("hfov") is None and (ph := photos_of(name)) and (h := spec_hfov(str(ph[0]))):
        return cam | {"hfov": h}
    return cam


def camera_json(name: str) -> dict:
    """inputs/<name>/camera.json; 404 for an unknown camera."""
    if name not in cameras():
        raise HTTPException(404, "unknown camera")
    return json.loads((INPUTS / name / "camera.json").read_text())


def missing(cam: dict) -> list[str]:
    """Required camera values that are not given."""
    return [k for k in REQUIRED if cam.get(k) is None]


app = FastAPI()
app.mount("/inputs", StaticFiles(directory=INPUTS), name="inputs")


@app.get("/")
def index():
    return FileResponse("web/index.html")


@app.get("/api/cameras")
def api_cameras():
    return {"cameras": {c: with_fov(c, camera_json(c)) | {"processed": pipeline.processed(c)} for c in cameras()}}


@app.put("/api/cameras/{name}")
def api_camera_save(name: str, install: dict):
    """Save the install values from the page to inputs/<name>/camera.json; null removes a key."""
    cam = camera_json(name) | {k: v for k, v in install.items() if k in INSTALL_KEYS}
    cam = {k: v for k, v in cam.items() if v is not None}
    (INPUTS / name / "camera.json").write_text(json.dumps(cam, indent=2, ensure_ascii=False))
    return with_country(cam)


@app.post("/api/process/{name}")
def api_process(name: str):
    """SpeciesNet, the silhouette and Metric3D depth on every photo (background, cached)."""
    cam = with_fov(name, with_country(camera_json(name)))
    if m := missing(cam):  # no partial runs: every install value is needed for a position
        raise HTTPException(400, "save the camera's install first, missing: " + ", ".join(m))
    job = pipeline.JOBS.get(name)
    if job and job["stage"] not in ("done", "error"):
        return job
    return pipeline.process(name, cam.get("country"))


@app.get("/api/process/{name}")
def api_process_state(name: str):
    return pipeline.JOBS.get(name) or {"stage": "done" if pipeline.processed(name) else "not started"}


class ResultsReq(BaseModel):
    camera: str
    install: dict  # values on the page (may be unsaved); null = not given


class PointReq(ResultsReq):
    photo: str
    u: float  # 0-1 across the photo
    v: float  # 0-1 down


def install_of(r: ResultsReq) -> dict:
    """Camera values from the page, FOV from EXIF when not given; errors if the camera is not ready."""
    camera_json(r.camera)  # 404 for an unknown camera
    if not pipeline.processed(r.camera):
        raise HTTPException(404, "photos not processed yet")
    install = r.install
    if install.get("hfov") is None:
        install["hfov"] = spec_hfov(str(photos_of(r.camera)[0]))
    if m := missing(install):
        raise HTTPException(400, "missing: " + ", ".join(m))
    return install


@app.post("/api/results")
def api_results(r: ResultsReq):
    res = pipeline.results(r.camera, install_of(r))
    (OUTPUTS / r.camera / "results.json").write_text(json.dumps(res, indent=1))
    return res


@app.post("/api/point")
def api_point(r: PointReq):
    return pipeline.point(r.camera, r.photo, r.u, r.v, install_of(r))
