"""Metric depth per photo: Metric3D v2 (ViT-Small, BSD-2), given the camera's focal length.

A single photo has no scale of its own. Metric3D predicts depth for a "canonical" camera with a focal length
of 1000 px and rescales it to the real camera's focal length, so the camera's field of view is what turns
its output into metres. Depth = metres along the lens axis, per pixel. Depth scales linearly with the focal
length, so the cache (float16 .npy) holds depth for a focal length of 1000 px at the photo's full size: multiply
by f_px / 1000 for the real camera. A changed field of view then needs no re-run.

The model is loaded through torch.hub from github.com/YvanYin/Metric3D (code + ~150 MB weights, cached in
~/.cache/torch/hub on first use). Two fixes let it run on a Mac:
  - it imports one helper from mmcv, which does not install on Apple Silicon: backend/vendor/mmcv stands in;
  - one line creates a tensor on device="cuda": that call is sent to this machine's device instead.
"""

import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import torch

VENDOR = Path(__file__).resolve().parent / "vendor"
IN_H, IN_W = 616, 1064             # Metric3D ViT input size
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
SAVE_SCALE = 0.5                   # depth maps are stored at half the photo's size
_model, _dev, _lock = None, None, threading.Lock()


def _load():
    global _model, _dev
    if _model is None:
        _dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        try:
            import mmcv  # noqa: F401
        except ImportError:
            sys.path.insert(0, str(VENDOR))
        if _dev != "cuda":
            lin = torch.linspace
            torch.linspace = lambda *a, **k: lin(*a, **(k | ({"device": _dev} if k.get("device") == "cuda" else {})))
        _model = torch.hub.load("yvanyin/metric3d", "metric3d_vit_small", pretrain=True, trust_repo=True)
        _model = _model.to(_dev).eval()
    return _model


def predict(photo: str, out: Path) -> np.ndarray:
    """Depth map (m along the lens axis) of one photo for a 1000 px focal length (full resolution). Cached."""
    if out.exists():
        return np.load(out).astype(np.float32)
    rgb = cv2.cvtColor(cv2.imread(photo), cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    s = min(IN_H / h, IN_W / w)
    im = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
    ph, pw = IN_H - im.shape[0], IN_W - im.shape[1]
    t, b, l, r = ph // 2, ph - ph // 2, pw // 2, pw - pw // 2
    im = cv2.copyMakeBorder(im, t, b, l, r, cv2.BORDER_CONSTANT, value=MEAN.tolist())
    x = torch.from_numpy(((im - MEAN) / STD).transpose(2, 0, 1).copy())[None].float()
    with _lock, torch.no_grad():
        model = _load()
        d, _, _ = model.inference({"input": x.to(_dev)})
    d = d.squeeze()[t:IN_H - b, l:IN_W - r] * s  # canonical 1000 px focal at input size -> 1000 px at full size
    size = (int(h * SAVE_SCALE), int(w * SAVE_SCALE))
    d = torch.nn.functional.interpolate(d[None, None].float(), size, mode="bilinear").squeeze().cpu().numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, d.astype(np.float16))
    return d
