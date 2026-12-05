# Trailscope

Trail-camera photos → which animal, how far from the camera, and where on the map.

Team 8 · Gothenburg Fixathon 2026 · Challenge 1A · [Pitch deck](https://docs.google.com/presentation/d/1QYMO5GXR5DnzmnnNHxJL2y9fZOLH5NeGN6oM2W774rA) ([PDF](docs/trailscope-pitch-deck.pdf))

## Demo video

[**▶ Watch the 60 s demo on YouTube**](https://youtu.be/tse_wUUsBrk) (or [the file](video/trailscope-demo.mp4)): the pitch video with a screen recording of the app.

## Features

- **Species.** Google SpeciesNet finds each animal and names it, limited to species living in the camera's country.
- **Distance.** Metric3D v2 depth, scaled by the camera's field of view, gives each animal's distance from the camera with a ± error.
- **Size.** Height and length of each animal, from its box at that distance.
- **Map.** The camera on an aerial image or satellite tiles. Each animal is a ring at its distance around the camera; with a yaw it becomes a circle at its spot.
- **Photo viewer.** Boxes, species and distances on every photo. Hover anywhere on a photo to read the distance of that spot.
- **Table.** Every animal: time, species, distance, height, length; with a yaw also direction and lat/lon.

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

```bash
uv run uvicorn backend.app:app --port 8000
```

Open <http://localhost:8000>. The first **Process** downloads the models (about 650 MB, once).

## Usage

1. **Add a camera:** a folder `inputs/<name>/` with
   - `photos/*.jpg`
   - `camera.json`:
     ```json
     {
       "title": "Moose crossing",
       "lat": 57.70, "lon": 11.97,
       "aerial": {"image": "aerial.png", "bounds": [[57.6995, 11.9690], [57.7005, 11.9710]]}
     }
     ```
     `aerial` is optional (satellite tiles otherwise).
2. **Pick it** in the Camera list.
3. **Check the fields:**
   - Latitude, Longitude: camera position (or click the map).
   - FOV °: read from the photos' camera model when known; enter it otherwise.
   - Yaw °, ± ° (optional): which way the lens points (0 = north) and its error.
4. Press **Process**. Each photo is processed once.
5. Read the results on the map, the photo and the table. Use ← / → to step through photos. Changing yaw or FOV updates at once; **Save** writes the fields to `camera.json`.

## Data used

Trailscope needs only the photos and the camera's position. Everything else is a model or a public map.

**Per camera (your input)**

| What | Used for |
|---|---|
| Photos (`.jpg`) | species, depth, distance |
| Camera latitude / longitude | where the camera, rings and animals go on the map |
| Field of view | turns depth into metres. Read from the camera model in the photos' EXIF (Reconyx HC600: 42°, spec sheet), or typed in |
| Yaw (optional) | which way the lens points: turns a ring into a spot |
| Aerial image (optional) | map background; satellite tiles (© Esri) otherwise |

**Models**, downloaded on first **Process**:

| Model | Used for | Licence |
|---|---|---|
| [Google SpeciesNet](https://github.com/google/cameratrapai) | finds animals, names the species, country filter | Apache 2.0 |
| [Metric3D v2](https://github.com/YvanYin/Metric3D) ViT-Small, via `torch.hub` | metric depth per pixel | BSD 2-Clause |

The country for the species filter comes from the GPS position, offline (`reverse_geocoder`, GeoNames).

**Not used:** no calibration file, camera height, tilt, pitch or roll, animal size tables, or the dataset's own species labels.

## Demo data

`data/oderdelta` holds a small subset of *Camera trap observations in Oder Delta, 2022 to 2024*
(Sharma et al. 2026, CC BY 4.0): Reconyx HC600 photos from 8 sites on the German–Polish border, with a
100 m orthophoto around each camera (© GeoBasis-DE/M-V 2025 for German sites, GUGiK for Polish sites).
Full sources and licences are in [`data/oderdelta/ATTRIBUTION.md`](data/oderdelta/ATTRIBUTION.md).

```bash
uv run python -m backend.oderdelta
```

This turns each site into a camera in `inputs/`. From the dataset it takes only the photos, the camera
position (`ortho.json` centre) and the orthophoto (`ortho.png`). Photos where the camera had been moved are
skipped.
