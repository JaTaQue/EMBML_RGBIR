"""Show the missed drones (FN) of one UAV-CB model on test, grouped by why they were missed.

    export EMBML_DATA=<your data folder>   # holds uav-cb/
    python tools/viz_fn_uavcb.py --run fusion_uavcb_sgd_sh24_drop03_e60_s0 --set fusion --thr 0.35   # the main model

FN at threshold thr = a picture whose drone has no detection with confidence >= thr and IoU >= 0.5. Why:
  low conf   : a box on the drone (IoU >= 0.5) exists but its confidence is below thr
  wrong place: a box with confidence >= thr exists, but it does not overlap the drone (IoU < 0.5)
  nothing    : no box at all on the drone (IoU >= 0.5, conf >= 0.001) and none above thr
Writes <data>/uav-cb/results/fn_<run>.png (IR crops, green = label, red = boxes with confidence >= 0.05).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 512


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])); i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="fusion_uavcb_sgd_sh24_drop03_e60_s0"); ap.add_argument("--set", default="fusion"); ap.add_argument("--thr", type=float, default=0.35)
    a = ap.parse_args()
    base = data_dir(None) / "uav-cb"
    model = YOLO(ROOT / "runs" / a.run / "weights" / "best.pt")
    names = [Path(l).stem for l in (base / "fusion" / "test.txt").read_text().split()]
    rows, store = [], {}
    for n in names:
        im = cv2.imread(str(base / a.set / "images" / "test" / f"{n}.png"), cv2.IMREAD_UNCHANGED)
        r = model.predict(im, imgsz=640, conf=0.001, iou=0.6, max_det=100, verbose=False, device="0")[0]
        xc, yc, w, h = (float(v) for v in (base / "fusion" / "labels" / "test" / f"{n}.txt").read_text().split()[1:5])
        g = [(xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H]
        gr = (base / "rgb_own" / "labels" / "test" / f"{n}.txt")
        gap = np.nan
        if gr.exists():
            xr, yr = (float(v) for v in gr.read_text().split()[1:3]); gap = float(np.hypot((xc - xr) * W, (yc - yr) * H))
        dets = [(float(s), [x1, y1, x2 - x1, y2 - y1]) for s, (x1, y1, x2, y2) in zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
        ok = [(s, d) for s, d in dets if iou(d, g) >= 0.5]
        if any(s >= a.thr for s, _ in ok):
            continue
        why = "low conf" if ok else ("wrong place" if any(s >= a.thr for s, _ in dets) else "nothing")
        rows.append(dict(name=n, why=why, size=max(g[2], g[3]), gap=gap, cat=n.split("_")[0], best_conf=max([s for s, _ in ok], default=0.0)))
        store[n] = (im, g, dets)
    df = pd.DataFrame(rows)
    print(f"{a.run}, threshold {a.thr}: {len(df)} FN of {len(names)} test pictures (recall {1 - len(df) / len(names):.3f})")
    print("\nwhy missed:\n", df["why"].value_counts().to_string())
    df["size bin"] = pd.cut(df["size"], [0, 20, 30, 45, 1000], labels=["<20 px", "20-30", "30-45", ">45"])
    tot = pd.Series([Path(l).stem.split("_")[0] for l in (base / "fusion" / "test.txt").read_text().split()]).value_counts()
    print("\nFN by background (FN / pictures in test):")
    for c, k in df["cat"].value_counts().items():
        print(f"  {c:11s} {k:3d} / {tot[c]:3d}  = {k / tot[c]:.2f}")
    print("\nFN by drone size:", df["size bin"].value_counts().sort_index().to_dict(), "| median size of the FN %.0f px (all test drones: see below)" % df["size"].median())
    print("median RGB-IR gap of the FN %.1f px" % df["gap"].median())
    order = {"nothing": 0, "wrong place": 1, "low conf": 2}
    df = df.sort_values(by=["why", "size"], key=lambda c: c.map(order) if c.name == "why" else c)
    R, S = 40, 3
    tiles = []
    for _, r in df.iterrows():
        im, g, dets = store[r["name"]]
        ir = cv2.cvtColor(im[:, :, 3], cv2.COLOR_GRAY2BGR) if im.shape[2] == 4 else im.copy()
        cx, cy = g[0] + g[2] / 2, g[1] + g[3] / 2
        x0 = int(min(max(cx - R, 0), W - 2 * R)); y0 = int(min(max(cy - R, 0), H - 2 * R))
        t = cv2.resize(ir[y0:y0 + 2 * R, x0:x0 + 2 * R].copy(), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
        box = lambda b, c: cv2.rectangle(t, (int((b[0] - x0) * S), int((b[1] - y0) * S)), (int((b[0] + b[2] - x0) * S), int((b[1] + b[3] - y0) * S)), c, 1)
        box(g, (0, 220, 0))
        for s, b in sorted(dets, key=lambda z: -z[0])[:3]:
            if s >= 0.05:
                box(b, (0, 0, 255)); cv2.putText(t, f"{s:.2f}", (int((b[0] - x0) * S), max(int((b[1] - y0) * S) - 2, 9)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        cap = np.full((26, t.shape[1], 3), 255, np.uint8)
        cv2.putText(cap, f"{r['name'][:-7]}{r['name'][-4:]} {r['size']:.0f}px", (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (25, 25, 25), 1)
        cv2.putText(cap, r["why"], (2, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 160) if r["why"] != "low conf" else (120, 80, 0), 1)
        tiles.append(np.vstack([cap, t]))
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows_ = [np.hstack([np.hstack([t, np.full((t.shape[0], 3, 3), 255, np.uint8)]) for t in tiles[i:i + cols]]) for i in range(0, len(tiles), cols)]
    out = base / "results" / f"fn_{a.run}.png"
    cv2.imwrite(str(out), np.vstack([np.vstack([r_, np.full((3, r_.shape[1], 3), 255, np.uint8)]) for r_ in rows_]))
    df.to_csv(base / "results" / f"fn_{a.run}.csv", index=False); print("wrote", out)


if __name__ == "__main__":
    main()
