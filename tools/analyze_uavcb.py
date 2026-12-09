"""Where do the UAV-CB models fail? Per-picture hit / IoU on test, grouped by drone size, RGB-IR box gap, background and drone model.

    export EMBML_DATA=<your data folder>   # holds uav-cb/
    python tools/analyze_uavcb.py [--split test]

For every picture the highest-confidence box of each model is compared with the label the model was trained on (IR box for IR and fusion, RGB box for RGB):
hit = top box has confidence >= 0.25 and IoU >= 0.5; iou = IoU of the top box (0 if none >= 0.05). Size = longest side of the IR box, gap = distance between the
RGB and the IR box centres (thermal pixels). Spearman correlation (95% bootstrap interval) of gap and size with the IoU is printed too.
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
MODELS = [("ir_uavcb_sgd_e60_s0", "ir", "IR"), ("rgb_own_uavcb_e30_s0", "rgb_own", "RGB"), ("fusion_uavcb_sgd_sh24_drop03_e60_s0", "fusion", "Fusion")]   # seed 0; --seed N swaps the suffix. Fusion = the main model; RGB = the 30-epoch RGB-only run (there is no 60-epoch one)


def box(base, sset, split, n):
    xc, yc, w, h = (float(v) for v in (base / sset / "labels" / split / f"{n}.txt").read_text().split()[1:5])
    return [(xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H]


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])); i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def spearman(x, y, n_boot=300, seed=0):
    """Spearman rho (Pearson correlation of the ranks) and a 95% bootstrap interval; no scipy."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    def rho(i):
        rx, ry = pd.Series(x[i]).rank().to_numpy(), pd.Series(y[i]).rank().to_numpy()
        return float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    b = [rho(rng.integers(0, len(x), len(x))) for _ in range(n_boot)]
    return rho(np.arange(len(x))), np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    models = [(r.replace("_s0", f"_s{a.seed}"), ss, t) for r, ss, t in MODELS]
    base = data_dir(None) / "uav-cb"
    names = [Path(l).stem for l in (base / "fusion" / f"{a.split}.txt").read_text().split()]
    rows = []
    for n in names:
        gi, gr = box(base, "fusion", a.split, n), box(base, "rgb_own", a.split, n)
        cat, uav, _ = n.split("_")
        rows.append(dict(name=n, cat=cat, uav=uav, size=max(gi[2], gi[3]), gap=float(np.hypot((gi[0] + gi[2] / 2) - (gr[0] + gr[2] / 2), (gi[1] + gi[3] / 2) - (gr[1] + gr[3] / 2)))))
    df = pd.DataFrame(rows)
    for run, sset, tag in models:
        model = YOLO(ROOT / "runs" / run / "weights" / "best.pt")
        hit, ious = [], []
        for n in names:
            img = cv2.imread(str(base / sset / "images" / a.split / f"{n}.png"), cv2.IMREAD_UNCHANGED)
            r = model.predict(img, imgsz=640, conf=0.05, iou=0.6, max_det=20, verbose=False, device="0")[0]
            g = box(base, sset, a.split, n)
            if len(r.boxes) == 0:
                hit.append(0); ious.append(0.0); continue
            k = int(r.boxes.conf.argmax()); x1, y1, x2, y2 = r.boxes.xyxy[k].tolist(); c = float(r.boxes.conf[k])
            v = iou([x1, y1, x2 - x1, y2 - y1], g)
            hit.append(int(c >= 0.25 and v >= 0.5)); ious.append(v)
        df[f"hit_{tag}"], df[f"iou_{tag}"] = hit, ious
    df["size_bin"] = pd.cut(df["size"], [0, 20, 30, 45, 1000], labels=["<20 px", "20-30", "30-45", ">45"])
    df["gap_bin"] = pd.cut(df["gap"], [-1, 5, 10, 20, 1000], labels=["<5 px", "5-10", "10-20", ">20"])
    print(f"\n{a.split}: {len(df)} pictures. Hit rate (top box conf>=0.25, IoU>=0.5) and mean IoU of the top box\n")
    for col, title in (("size_bin", "drone size (longest side of the IR box)"), ("gap_bin", "RGB-IR box gap"), ("cat", "background"), ("uav", "drone model (1 Matrice 350 RTK, 2 Matrice 4E)")):
        g = df.groupby(col, observed=True)
        out = pd.DataFrame({"n": g.size()})
        for _, _, t in MODELS:
            out[f"hit {t}"] = g[f"hit_{t}"].mean().round(2)
        for _, _, t in MODELS:
            out[f"IoU {t}"] = g[f"iou_{t}"].mean().round(2)
        out["fusion-IR hit"] = (out["hit Fusion"] - out["hit IR"]).round(2)
        print(f"-- by {title}\n{out.to_string()}\n")
    print("Spearman correlation with the IoU of the top box:")
    for _, _, t in MODELS:
        g_ = spearman(df["gap"], df[f"iou_{t}"]); s_ = spearman(df["size"], df[f"iou_{t}"])
        print(f"  {t:7s} gap: rho {g_[0]:+.2f} [{g_[1]:+.2f}, {g_[2]:+.2f}]   size: rho {s_[0]:+.2f} [{s_[1]:+.2f}, {s_[2]:+.2f}]")
    d = df["iou_Fusion"] - df["iou_IR"]
    r_ = spearman(df["gap"], d)
    print(f"  fusion minus IR (IoU) vs gap: rho {r_[0]:+.2f} [{r_[1]:+.2f}, {r_[2]:+.2f}]")
    df.to_csv(base / "results" / f"per_picture_{a.split}_s{a.seed}.csv", index=False)


if __name__ == "__main__":
    main()
