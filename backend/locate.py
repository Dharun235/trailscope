"""Detections + metric depth maps + camera -> how far each animal is, and where on the map.

Distance from the depth model (backend/depth.py: Metric3D v2 given the camera's focal length):
    depth along the lens axis   z = median depth over the middle of the animal's box (its body, not the
                                    background round it)
    distance                      = z * |pixel ray through the box centre|   (longer towards the frame edges)
Error: DEPTH_REL (the model's own error, see below) and the depth spread over the body.
DEPTH_REL = 15 %: on demo cameras 33-DE and 62-DE, Metric3D's animal distances agreed within 10-20 % with a
separate estimate from species' average heights. No ground-truth distances exist yet to measure the true error.
The depth of the ground right in front of the lens is less reliable (it puts the ground 1.1-1.8 m below a 0.5 m
lens), so only the animals' own depth is used.
Size: the box at that distance gives the animal's height (box not cut at top or bottom) and length (side view).

Camera (camera.json). Required: lat, lon (camera position), hfov (horizontal field of view; by default from the
camera model in the photos' EXIF). Optional: heading, heading_err = yaw, the compass direction of the lens, and its
error (deg). With a yaw each animal is a circle at its spot on the map; without, a ring at its distance.
"""

import math

import numpy as np

REQUIRED = ["lat", "lon", "hfov"]
OPTIONAL = ["heading", "heading_err"]
M_PER_DEG_LAT = 111_320
DEPTH_REL = 0.15


def ray(u, v, W, H, f):
    """Pixel -> (right, down) per unit depth along the lens axis."""
    return (u - W / 2) / f, (v - H / 2) / f


def body_depth(dmap: np.ndarray, bbox) -> tuple[float, float] | None:
    """Median depth over the middle half of the box, and its spread (IQR / 1.35); None if empty."""
    h, w = dmap.shape
    x, y, bw, bh = bbox
    r0, c0 = int((y + bh * .25) * h), int((x + bw * .25) * w)
    core = dmap[r0:max(r0 + 1, int((y + bh * .75) * h)), c0:max(c0 + 1, int((x + bw * .75) * w))]
    core = core[np.isfinite(core) & (core > 0)]
    if core.size == 0:
        return None
    q1, med, q3 = np.percentile(core, [25, 50, 75])
    return float(med), float((q3 - q1) / 1.35)


def measure(det: dict, W: int, H: int, f: float, dmap: np.ndarray) -> dict:
    """One detection -> {distance_m, sigma_range_m, right_m, forward_m, body_m, height_m?, length_m?},
    or {"why": reason} when it cannot be measured.

    dmap is depth.predict's map (metres for a 1000 px focal length); it is scaled here to this camera's f."""
    x, y, bw, bh = det["bbox"]
    shape = det.get("shape") or {}
    cut = shape.get("cut") or {"feet": y + bh >= 0.98, "top": y <= 0.01, "side": x <= 0.01 or x + bw >= 0.99}
    bd = body_depth(dmap, det["bbox"])
    if bd is None:
        return {"why": "no depth over the animal"}
    z, spread = bd[0] * f / 1000, bd[1] * f / 1000
    rx, ry = ray((x + bw / 2) * W, (y + bh / 2) * H, W, H, f)
    norm = math.sqrt(1 + rx * rx + ry * ry)
    out = {"distance_m": z * norm, "sigma_range_m": z * norm * math.hypot(DEPTH_REL, spread / z),
           "right_m": z * rx, "forward_m": z, "body_m": bw * W * z / f / 2}
    if not cut["top"] and not cut["feet"]:
        out["height_m"] = bh * H * z / f
    if shape.get("view") == "side" and not cut["side"]:
        out["length_m"] = bw * W * z / f
    return out


def to_latlon(cam, right, fwd):
    """Metres right / forward of the camera -> lat, lon, bearing (deg from north). Needs cam["heading"]."""
    b = math.radians(cam["heading"])
    north = fwd * math.cos(b) - right * math.sin(b)
    east = fwd * math.sin(b) + right * math.cos(b)
    return (cam["lat"] + north / M_PER_DEG_LAT,
            cam["lon"] + east / (M_PER_DEG_LAT * math.cos(math.radians(cam["lat"]))),
            math.degrees(math.atan2(east, north)) % 360)
