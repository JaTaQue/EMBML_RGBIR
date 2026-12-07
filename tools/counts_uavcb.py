"""TP, FP, FN, precision and recall of UAV-CB models at one confidence threshold, chosen on val (max F1) and applied to test.

    export EMBML_DATA=<your data folder>   # holds uav-cb/
    python tools/counts_uavcb.py [--seeds 0 1 2]

Models per seed k: IR = ir_uavcb_sgd_e60_s<k>, early = the MAIN model fusion_uavcb_sgd_sh24_drop03_e60_s<k> (early fusion + RGB dropout; change it with --early-run),
mid = midfusion_uavcb_sgd_sh24_e60_s<k> (left out when its run folder is not in runs/).
Every picture has exactly one drone. A detection (confidence >= threshold) is a TP if its IoU with that drone is >= 0.5 and it is the highest-confidence
such box; every other detection is an FP (wrong place, background, or a second box on the same drone); a drone with no TP is an FN.
Threshold: the one with the best F1 on val (grid 0.05 to 0.90), then the same threshold on test. Also printed: the fixed threshold 0.25.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 512
GRID = np.round(np.arange(0.05, 0.91, 0.05), 2)


def label(base, split, n):
    xc, yc, w, h = (float(v) for v in (base / "fusion" / "labels" / split / f"{n}.txt").read_text().split()[1:5])
    return [(xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H]


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])); i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def run_model(run, sset, split, base):
    model = YOLO(ROOT / "runs" / run / "weights" / "best.pt")
    names = [Path(l).stem for l in (base / "fusion" / f"{split}.txt").read_text().split()]
    out = []
    for n in names:
        r = model.predict(cv2.imread(str(base / sset / "images" / split / f"{n}.png"), cv2.IMREAD_UNCHANGED), imgsz=640, conf=0.001, iou=0.6, max_det=100, verbose=False, device="0")[0]
        g = label(base, split, n)
        dets = [(float(s), iou([x1, y1, x2 - x1, y2 - y1], g)) for s, (x1, y1, x2, y2) in zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
        out.append(dets)
    return out


def counts(preds, thr):
    tp = fp = fn = 0
    for dets in preds:
        keep = [(s, i) for s, i in dets if s >= thr]
        hit = [s for s, i in keep if i >= 0.5]
        if hit:
            tp += 1; fp += len(keep) - 1
        else:
            fn += 1; fp += len(keep)
    return tp, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--early-run", default="fusion_uavcb_sgd_sh24_drop03_e60_s%d", help="run name of the early-fusion model, %%d = seed"); a = ap.parse_args()
    base = data_dir(None) / "uav-cb"
    spec = [("IR only", "ir_uavcb_sgd_e60_s%d", "ir"), ("Early fusion", a.early_run, "fusion"), ("Mid fusion", "midfusion_uavcb_sgd_sh24_e60_s%d", "fusion")]
    spec = [x for x in spec if all((ROOT / "runs" / (x[1] % s)).is_dir() for s in a.seeds)]   # skip a model whose runs are not here
    rows = {}
    for tag, pat, sset in spec:
        for s in a.seeds:
            v, t = run_model(pat % s, sset, "val", base), run_model(pat % s, sset, "test", base)
            f1 = [prf(*counts(v, th))[2] for th in GRID]
            th = float(GRID[int(np.argmax(f1))])
            rows[(tag, s)] = dict(thr=th, val_f1=max(f1), test=counts(t, th), test25=counts(t, 0.25), n=len(t))
            print(f"done {tag} seed {s}", flush=True)
    print(f"\nTEST, {rows[(spec[0][0], a.seeds[0])]['n']} pictures, one drone each. Threshold chosen on val (max F1).")
    print(f"{'model':13s} seed  thr   TP   FP   FN  precision recall   F1")
    for tag, _, _ in spec:
        agg = np.zeros(3)
        for s in a.seeds:
            r = rows[(tag, s)]; tp, fp, fn = r["test"]; p, rc, f = prf(tp, fp, fn); agg += (tp, fp, fn)
            print(f"{tag:13s} {s:>4d}  {r['thr']:.2f} {tp:4d} {fp:4d} {fn:4d}   {p:.3f}    {rc:.3f}  {f:.3f}")
        k = len(a.seeds); p, rc, f = prf(*agg)
        print(f"{tag:13s} mean       {agg[0]/k:5.1f} {agg[1]/k:4.1f} {agg[2]/k:4.1f}   {p:.3f}    {rc:.3f}  {f:.3f}\n")
    print("Fixed threshold 0.25 (mean over seeds):")
    for tag, _, _ in spec:
        agg = np.sum([rows[(tag, s)]["test25"] for s in a.seeds], axis=0); k = len(a.seeds); p, rc, f = prf(*agg)
        print(f"{tag:13s} TP {agg[0]/k:5.1f} FP {agg[1]/k:5.1f} FN {agg[2]/k:5.1f}  precision {p:.3f} recall {rc:.3f} F1 {f:.3f}")


if __name__ == "__main__":
    main()
