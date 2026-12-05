"""Per-detection animal shape from an OpenCV GrabCut silhouette seeded with the detector box (no extra model).

  view    silhouette width / height: >= 1.3 side, <= 0.9 end-on, else oblique
  cut     feet / top / side of the box at the frame edge or a burned-in info strip: no height (top / feet)
          or length (side) is given for a cut animal
"""

import cv2
import numpy as np

SIDE_MIN, END_MAX = 1.3, 0.9   # silhouette W/H thresholds
FILL_OK = (0.15, 0.95)         # silhouette share of the box outside this: GrabCut failed -> no shape
SPAN_MIN = (0.4, 0.6)          # silhouette must span this share of the box width, height (else a fragment)
MAX_SIDE = 240                 # GrabCut works on the crop scaled to this many px (speed)
EDGE = 0.005                   # box within this of the frame / strip edge = touches it


def strip_rows(frames: list[str]) -> tuple[float, float]:
    """Burned-in info strips (camera-trap date / temperature bars): fractions of the frame height at
    the top and bottom where >80 % of the pixels are near-black in the first frames. (0, 0) if none."""
    fr = []
    for p in frames[:5]:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        H = g.shape[0]
        dark = (g < 40).mean(axis=1) > 0.8

        def run(rows):
            n = 0
            for r in rows:
                if not dark[r]:
                    break
                n += 1
            return n if n <= 0.15 * H else 0  # longer than 15 %: a dark scene, not a strip
        fr.append((run(range(H)) / H, run(range(H - 1, -1, -1)) / H))
    return (min(f[0] for f in fr), min(f[1] for f in fr)) if fr else (0.0, 0.0)


def cut_flags(bbox, strip) -> dict:
    x, y, w, h = bbox
    top, bottom = strip
    return {"feet": y + h >= 1 - bottom - EDGE, "top": y <= top + EDGE, "side": x <= EDGE or x + w >= 1 - EDGE}


def silhouette(img, bbox):
    """GrabCut mask of the animal in its box (bool, over the scaled crop) or None."""
    Hh, Ww = img.shape[:2]
    x, y, w, h = bbox
    x0, y0 = max(0, int((x - 0.1 * w) * Ww)), max(0, int((y - 0.1 * h) * Hh))
    x1, y1 = min(Ww, int(np.ceil((x + 1.1 * w) * Ww))), min(Hh, int(np.ceil((y + 1.1 * h) * Hh)))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return None
    s = min(1.0, MAX_SIDE / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    rect = (int((x * Ww - x0) * s), int((y * Hh - y0) * s), max(2, int(w * Ww * s)), max(2, int(h * Hh * s)))
    rect = (rect[0], rect[1], min(rect[2], small.shape[1] - rect[0]), min(rect[3], small.shape[0] - rect[1]))
    mask = np.zeros(small.shape[:2], np.uint8)
    try:
        cv2.grabCut(small, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    m = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    m = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))  # largest piece: drops stray fragments
    if not FILL_OK[0] <= m.sum() / (rect[2] * rect[3]) <= FILL_OK[1]:
        return None
    ys, xs = np.nonzero(m)
    if (np.ptp(xs) + 1) < SPAN_MIN[0] * rect[2] or (np.ptp(ys) + 1) < SPAN_MIN[1] * rect[3]:
        return None
    return m


def shape(img, bbox, strip=(0.0, 0.0)) -> dict:
    """{cut: {feet, top, side}} plus, when the silhouette is usable: view."""
    out = {"cut": cut_flags(bbox, strip)}
    m = silhouette(img, bbox)
    if m is None:
        return out
    ys, xs = np.nonzero(m)
    xa, xb = np.percentile(xs, [2, 98])
    ya, yb = np.percentile(ys, [2, 98])
    wh = (xb - xa + 1) / (yb - ya + 1)
    view = "side" if wh >= SIDE_MIN else "end" if wh <= END_MAX else "oblique"
    return out | {"view": view}
