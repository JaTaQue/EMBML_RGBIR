"""IR only vs early fusion on UAV-CB: precision-recall curve, recall per background and why drones are missed (3 seeds).

    export EMBML_DATA=<your data folder>
    python tools/early_vs_ir_report.py [--seeds 0 1 2]
Models: IR = ir_uavcb_sgd_e60_s<k> (set ir), early = the MAIN model fusion_uavcb_sgd_sh24_drop03_e60_s<k> (early fusion + RGB dropout, set fusion; change it with --early-run). Scored against the thermal label.
Threshold = best F1 on val (grid 0.05 to 0.90), applied to test. TP = highest-confidence box with IoU >= 0.5 with the drone, other boxes = FP,
no TP = FN (as tools/counts_uavcb.py). FN reasons at the threshold: 'wrong place' (a box >= threshold with IoU 0.1 to 0.5 but none >= 0.5),
'weak' (a box with IoU >= 0.5 exists but its confidence is below the threshold), 'nothing' (no box near the drone at all).
Writes <data>/uav-cb/results/early_vs_ir.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 512
EARLY_RUN = "fusion_uavcb_sgd_sh24_drop03_e60_s{}"   # the main model; pr_val.py uses it too
GRID = np.round(np.arange(0.05, 0.91, 0.05), 2)
CURVE = np.round(np.concatenate([np.arange(0.01, 0.1, 0.01), np.arange(0.1, 0.96, 0.025)]), 3)


def gt(base, split, n):
    xc, yc, w, h = (float(v) for v in (base / "fusion" / "labels" / split / f"{n}.txt").read_text().split()[1:5])
    return [(xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H]


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])); i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def predict(run, sset, split, base):
    model = YOLO(ROOT / "runs" / run / "weights" / "best.pt")
    names = [Path(l).stem for l in (base / sset / f"{split}.txt").read_text().split()]
    out = {}
    for n in names:
        img = cv2.imread(str(base / sset / "images" / split / f"{n}.png"), cv2.IMREAD_UNCHANGED)
        r = model.predict(img, imgsz=640, conf=0.001, iou=0.6, max_det=100, verbose=False, device="0")[0]
        out[n] = [(float(s), [x1, y1, x2 - x1, y2 - y1]) for s, (x1, y1, x2, y2) in zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
    return names, out


def counts(names, preds, g, thr):
    tp = fp = fn = 0
    for n in names:
        boxes = [(s, b) for s, b in preds[n] if s >= thr]
        hit = any(iou(b, g[n]) >= 0.5 for s, b in boxes)
        tp += hit; fn += not hit
        fp += len(boxes) - hit
    return tp, fp, fn


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--early-run", default=EARLY_RUN, help="run name of the early-fusion model, {} = seed"); a = ap.parse_args()
    base = data_dir(None) / "uav-cb"
    res = {}
    for key, tmpl, sset in (("ir", "ir_uavcb_sgd_e60_s{}", "ir"), ("early", a.early_run, "fusion")):
        curves, cats, reasons, thrs, tots = [], {}, {"wrong place": 0, "weak": 0, "nothing": 0}, [], []
        for k in a.seeds:
            run = tmpl.format(k)
            vn, vp = predict(run, sset, "val", base); vg = {n: gt(base, "val", n) for n in vn}
            f1 = []
            for t in GRID:
                tp, fp, fn = counts(vn, vp, vg, t); f1.append(2 * tp / (2 * tp + fp + fn))
            thr = float(GRID[int(np.argmax(f1))]); thrs.append(thr)
            tn, tpred = predict(run, sset, "test", base); tg = {n: gt(base, "test", n) for n in tn}
            curves.append([(lambda c: (c[0] / (c[0] + c[1]) if c[0] + c[1] else 1.0, c[0] / len(tn)))(counts(tn, tpred, tg, t)) for t in CURVE])
            tp, fp, fn = counts(tn, tpred, tg, thr); tots.append((tp, fp, fn))
            for n in tn:
                cat = n.split("_")[0]
                boxes = [(s, b) for s, b in tpred[n] if s >= thr]
                hit = any(iou(b, tg[n]) >= 0.5 for s, b in boxes)
                c = cats.setdefault(cat, [0, 0]); c[0] += hit; c[1] += 1
                if not hit:
                    if any(0.1 <= iou(b, tg[n]) for s, b in boxes): reasons["wrong place"] += 1
                    elif any(iou(b, tg[n]) >= 0.5 for s, b in tpred[n]): reasons["weak"] += 1
                    else: reasons["nothing"] += 1
            print(key, run, "thr", thr, "TP FP FN", tots[-1], flush=True)
        res[key] = dict(thr=thrs, tp_fp_fn=tots, curve=np.mean(curves, 0).tolist(), per_cat={c: v[0] / v[1] for c, v in cats.items()},
                        cat_n={c: v[1] // len(a.seeds) for c, v in cats.items()}, fn_reasons={k2: v / len(a.seeds) for k2, v in reasons.items()})
    res["curve_thr"] = CURVE.tolist()
    out = base / "results" / "early_vs_ir.json"
    out.write_text(json.dumps(res))
    print("wrote", out)
    for k in ("ir", "early"):
        print(k, {c: round(v, 3) for c, v in res[k]["per_cat"].items()}, res[k]["fn_reasons"], res[k]["tp_fp_fn"])


if __name__ == "__main__":
    main()
