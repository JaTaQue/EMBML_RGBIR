"""Shared helpers of the Anti-UAV v5 preparation tools (antiuav_*.py). Not run on its own.

Decisions are in <data>/anti-uav/anti-uav-decisions.md (D1, D2, D8).
"""

import json
from pathlib import Path

import numpy as np

DRONE, W, H = 5, 640, 512
RGB_W, RGB_H = 1920, 1080
MAX_RES = 5.0            # D0a, px
S_BAND = (0.30, 0.37)    # D1 (a)
MAD_K, MAD_FLOOR = 5.0, 0.02   # D1 (b)
MIN_PAIRS = 20           # D2


def raw_dir(data):
    return Path(data) / "anti-uav" / "raw"


def list_videos(data):
    """[(official split, video name, folder)] sorted by split then name."""
    out = []
    for sp in ("train", "val", "test"):
        out += [(sp, d.name, d) for d in sorted((raw_dir(data) / sp).iterdir()) if d.is_dir()]
    return out


def load(d):
    return json.load(open(d / "infrared.json")), json.load(open(d / "visible.json"))


def rect(js, i):
    """[x, y, w, h] of frame i if the drone exists and the rect has 4 numbers, else None."""
    if i < len(js["exist"]) and js["exist"][i] and len(js["gt_rect"][i]) == 4:
        return js["gt_rect"][i]
    return None


def recording(video):
    return "_".join(video.split("_")[:2])   # D8: the date_time part


def centre(r):
    return [r[0] + r[2] / 2, r[1] + r[3] / 2]


def fit(ir, vi):
    """D2: dict(s, tx, ty, median residual, n, spread of RGB centres) of IR = s*RGB + t, or None."""
    n = min(len(ir["exist"]), len(vi["exist"]))
    ok = [i for i in range(n) if rect(ir, i) and rect(vi, i)]
    if len(ok) < MIN_PAIRS:
        return None
    a = np.array([centre(vi["gt_rect"][i]) for i in ok])
    b = np.array([centre(ir["gt_rect"][i]) for i in ok])
    A = np.c_[a.reshape(-1), np.tile([1, 0], len(a)), np.tile([0, 1], len(a))]
    s, tx, ty = np.linalg.lstsq(A, b.reshape(-1), rcond=None)[0]
    res = np.linalg.norm((A @ [s, tx, ty] - b.reshape(-1)).reshape(-1, 2), axis=1)
    return dict(s=float(s), tx=float(tx), ty=float(ty), res=float(np.median(res)), n=len(ok),
                spread=float(np.sqrt(a.var(axis=0).sum())), per_frame={i: float(r) for i, r in zip(ok, res)})


def plausible(s, all_s):
    """D1: (a) fixed band, (b) robust distance to the median of all fitted videos."""
    all_s = np.asarray(all_s)
    med = np.median(all_s)
    mad = np.median(np.abs(all_s - med))
    lim = max(MAD_K * 1.4826 * mad, MAD_FLOOR)
    return bool(S_BAND[0] <= s <= S_BAND[1] and abs(s - med) <= lim), float(med), float(mad), float(lim)


def valid_rgb_rect(s, tx, ty):
    """The area of the 640x512 grid that the warped RGB covers: x0, y0, x1, y1."""
    return tx, ty, tx + RGB_W * s, ty + RGB_H * s


def blob_iou(gray, box):
    """Tightness of an IR box: IoU of the box with the box of the blob around the strongest pixel.

    box = x0, y0, x1, y1 (px). The blob is the connected part of the area inside the box grown by 50 %
    where |pixel - median of the ring| >= half of the largest such difference inside the box.
    Returns (iou, contrast) or None if the box is too small or the area is flat."""
    import cv2
    x0, y0, x1, y1 = box
    m = max(x1 - x0, y1 - y0)
    X0, Y0, X1, Y1 = max(0, int(x0 - m)), max(0, int(y0 - m)), min(gray.shape[1], int(np.ceil(x1 + m))), min(gray.shape[0], int(np.ceil(y1 + m)))
    big = gray[Y0:Y1, X0:X1].astype(np.float32)
    if big.size == 0:
        return None
    inb = np.zeros(big.shape, bool)
    inb[max(0, int(y0) - Y0):max(1, int(np.ceil(y1)) - Y0), max(0, int(x0) - X0):max(1, int(np.ceil(x1)) - X0)] = True
    if not inb.any() or inb.all():
        return None
    d = np.abs(big - np.median(big[~inb]))
    peak = d[inb].max()
    if peak < 8:                       # flat: no object found in the box
        return None
    core = (d >= 0.5 * peak).astype(np.uint8)
    grow = np.zeros(big.shape, np.uint8)
    pad = int(0.25 * m) + 1
    gy0, gx0 = max(0, int(y0) - Y0 - pad), max(0, int(x0) - X0 - pad)
    grow[gy0:int(np.ceil(y1)) - Y0 + pad, gx0:int(np.ceil(x1)) - X0 + pad] = 1
    core &= grow
    n, lab = cv2.connectedComponents(core)
    iy, ix = np.unravel_index(np.argmax(np.where(inb, d, -1)), d.shape)
    if lab[iy, ix] == 0:
        return None
    ys, xs = np.nonzero(lab == lab[iy, ix])
    bx0, by0, bx1, by1 = xs.min() + X0, ys.min() + Y0, xs.max() + 1 + X0, ys.max() + 1 + Y0
    iw = max(0, min(x1, bx1) - max(x0, bx0))
    ih = max(0, min(y1, by1) - max(y0, by0))
    inter = iw * ih
    union = (x1 - x0) * (y1 - y0) + (bx1 - bx0) * (by1 - by0) - inter
    return float(inter / union), float(peak)


SIZE_EDGES = [0, 6, 8, 12, 20, 40, 1e9]
SIZE_LABELS = ["<6", "6-8", "8-12", "12-20", "20-40", "40+"]


def size_label(s):
    return SIZE_LABELS[int(np.searchsorted(SIZE_EDGES, s, side="right")) - 1]


def contrast_edges(values):
    """Terciles of the IR contrast of all v5 train drone boxes (fixed once, written to the coverage folder)."""
    return [float(np.percentile(values, 33.3)), float(np.percentile(values, 66.7))]


def contrast_label(c, edges):
    return "low" if c < edges[0] else ("mid" if c < edges[1] else "high")
