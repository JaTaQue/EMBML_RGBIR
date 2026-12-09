"""Where does early fusion fail? Test pictures that early fusion misses and IR-only finds, with hit rates by RGB-IR box gap, background and drone size.

    export EMBML_DATA=<your data folder>   # holds uav-cb/
    python tools/viz_early_fusion_errors.py [--seed 0]

Models (seed k): early = the MAIN model fusion_uavcb_sgd_sh24_drop03_e60_s<k> (4 channels in the first layer, RGB dropout; --early-run changes it), IR = ir_uavcb_sgd_e60_s<k>, mid = midfusion_uavcb_sgd_sh24_e60_s<k>.
Hit = highest-confidence box has conf >= 0.25 and IoU >= 0.5 with the thermal label. Writes <data>/uav-cb/results/early_fusion_errors.png.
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


def lab(base, sset, n):
    xc, yc, w, h = (float(v) for v in (base / sset / "labels" / "test" / f"{n}.txt").read_text().split()[1:5])
    return [(xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H]


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])); i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--early-run", default="fusion_uavcb_sgd_sh24_drop03_e60_s{}", help="run name of the early-fusion model, {} = seed"); a = ap.parse_args()
    base = data_dir(None) / "uav-cb"
    names = [Path(l).stem for l in (base / "rgb_own" / "test.txt").read_text().split()]
    spec = {"IR only": (f"ir_uavcb_sgd_e60_s{a.seed}", "ir"), "Early fusion": (a.early_run.format(a.seed), "fusion"), "Mid fusion": (f"midfusion_uavcb_sgd_sh24_e60_s{a.seed}", "fusion")}
    pred = {}
    for t, (run, sset) in spec.items():
        m = YOLO(ROOT / "runs" / run / "weights" / "best.pt"); pred[t] = {}
        for n in names:
            r = m.predict(cv2.imread(str(base / sset / "images" / "test" / f"{n}.png"), cv2.IMREAD_UNCHANGED), imgsz=640, conf=0.05, iou=0.6, max_det=10, verbose=False, device="0")[0]
            pred[t][n] = [(float(s), [x1, y1, x2 - x1, y2 - y1]) for s, (x1, y1, x2, y2) in zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
    rows = []
    for n in names:
        gi, gr = lab(base, "fusion", n), lab(base, "rgb_own", n)
        r = dict(name=n, cat=n.split("_")[0], size=max(gi[2], gi[3]), gap=float(np.hypot(gi[0] + gi[2] / 2 - gr[0] - gr[2] / 2, gi[1] + gi[3] / 2 - gr[1] - gr[3] / 2)))
        for t in spec:
            top = max(pred[t][n], key=lambda z: z[0]) if pred[t][n] else None
            r[t] = int(top is not None and top[0] >= 0.25 and iou(top[1], gi) >= 0.5)
        rows.append(r)
    df = pd.DataFrame(rows)
    df["gap bin"] = pd.cut(df["gap"], [-1, 5, 10, 20, 1000], labels=["<5 px", "5-10", "10-20", ">20"]); df["size bin"] = pd.cut(df["size"], [0, 20, 30, 45, 1000], labels=["<20 px", "20-30", "30-45", ">45"])
    print(f"seed {a.seed}, test {len(df)} pictures: hit rate overall:", {t: round(df[t].mean(), 3) for t in spec})
    for col in ("gap bin", "size bin", "cat"):
        g = df.groupby(col, observed=True); out = pd.DataFrame({"n": g.size(), **{t: g[t].mean().round(2) for t in spec}}); out["early - IR"] = (out["Early fusion"] - out["IR only"]).round(2)
        print(f"\n-- by {col}\n{out.to_string()}")
    only = df[(df["Early fusion"] == 0) & (df["IR only"] == 1)]
    both_miss = df[(df["Early fusion"] == 0) & (df["IR only"] == 0)]
    print(f"\nearly fusion misses, IR finds: {len(only)}; early misses AND IR misses: {len(both_miss)}; early finds, IR misses: {int(((df['Early fusion']==1)&(df['IR only']==0)).sum())}")
    print("of the pictures early fusion misses but IR finds: mid fusion finds", int(only["Mid fusion"].sum()), "of", len(only), "| median RGB-IR gap %.1f px (all test pictures %.1f)" % (only["gap"].median(), df["gap"].median()))
    rng = np.random.default_rng(2)
    far = only[only["gap"] > 12]; pick = list(rng.choice(far["name"], min(3, len(far)), replace=False)) + list(rng.choice(only[only["gap"] <= 12]["name"], 2, replace=False))
    R, rowsimg = 56, []
    for n in pick:
        gi, gr = lab(base, "fusion", n), lab(base, "rgb_own", n)
        cx, cy = gi[0] + gi[2] / 2, gi[1] + gi[3] / 2
        x0 = int(min(max(cx - R, 0), W - 2 * R)); y0 = int(min(max(cy - R, 0), H - 2 * R))
        fi = cv2.imread(str(base / "fusion" / "images" / "test" / f"{n}.png"), cv2.IMREAD_UNCHANGED)
        rgb = np.ascontiguousarray(fi[:, :, [2, 1, 0]]); ir = cv2.cvtColor(fi[:, :, 3], cv2.COLOR_GRAY2BGR)
        def tile(img, title, preds=None, rgbbox=False):
            t = cv2.resize(img[y0:y0 + 2 * R, x0:x0 + 2 * R].copy(), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            box = lambda b, c: cv2.rectangle(t, (int((b[0] - x0) * 3), int((b[1] - y0) * 3)), (int((b[0] + b[2] - x0) * 3), int((b[1] + b[3] - y0) * 3)), c, 1)
            box(gi, (0, 220, 0))                       # green = IR label
            if rgbbox:
                box(gr, (255, 160, 0))                 # blue = RGB label (mapped)
            for s, b in sorted(preds or [], key=lambda z: -z[0])[:2]:
                if s >= 0.25:
                    box(b, (0, 0, 255)); cv2.putText(t, f"{s:.2f}", (int((b[0] - x0) * 3), max(int((b[1] - y0) * 3) - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            cap = np.full((22, t.shape[1], 3), 255, np.uint8); cv2.putText(cap, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1)
            return np.vstack([cap, t])
        r_ = df[df["name"] == n].iloc[0]
        tiles = [tile(rgb, f"RGB (green IR box, blue RGB box) gap {r_['gap']:.0f}px", None, True), tile(ir, "IR only", pred["IR only"][n]), tile(ir, "Early fusion", pred["Early fusion"][n]), tile(ir, "Mid fusion", pred["Mid fusion"][n])]
        cap2 = np.full((20, sum(t.shape[1] for t in tiles) + 12, 3), 255, np.uint8)
        cv2.putText(cap2, f"{n}  drone {r_['size']:.0f}px   green = IR label, red = prediction (conf >= 0.25), shown on the IR picture", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1)
        sep = np.full((tiles[0].shape[0], 4, 3), 255, np.uint8)
        rowsimg.append(np.vstack([cap2, np.hstack([x for t in tiles for x in (t, sep)][:-1])]))
    out = base / "results" / "early_fusion_errors.png"; cv2.imwrite(str(out), np.vstack(rowsimg)); print("wrote", out)


if __name__ == "__main__":
    main()
