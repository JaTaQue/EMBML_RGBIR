"""Late fusion of an IR-only and an RGB-only UAV-CB model: no training, only the two sets of predictions are combined.

    export EMBML_DATA=<your data folder>   # holds uav-cb/
    python tools/late_fusion_uavcb.py --split val  --ir ir_uavcb_sgd_e60_s0 --rgb rgb_own_uavcb_e30_s0          # choose the rule on val
    python tools/late_fusion_uavcb.py --split test --ir ir_uavcb_sgd_e60_s0 --rgb rgb_own_uavcb_e30_s0 --rule avg0.5   # score the chosen rule once

Why: the IR and RGB models fail on different backgrounds (building: RGB 0.85, IR 0.78; vegetation: IR 0.87, RGB 0.73), so agreement of the two should
help. The boxes are scored against the IR labels, so the IR model gives the BOX and the RGB model only changes the SCORE: for each IR detection
the best RGB detection whose centre lies within one box length (the longest side of the IR box) is its partner (partner score 0 if none).
Rules: ir (IR alone), rgb (RGB alone, boxes not corrected for the RGB-IR gap), avgW (score = (1-W) IR + W RGB, W = 0.3, 0.5), geo (sqrt of IR x max(RGB, 0.02)),
max, avg0.5+rgb (avg 0.5, plus the RGB detections with no IR partner, at half their score, with their own box).
The cost of this fusion is TWO models: parameters, GFLOPs and time are the sum of both.
Output: COCO AP (pycocotools) of every rule and the recall at 0.05 false alarms per picture.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 512


def predict(run, sset, names, base, split):
    model = YOLO(ROOT / "runs" / run / "weights" / "best.pt")
    out = {}
    for n in names:
        img = cv2.imread(str(base / sset / "images" / split / f"{n}.png"), cv2.IMREAD_UNCHANGED)
        r = model.predict(img, imgsz=640, conf=0.001, iou=0.6, max_det=100, verbose=False, device="0")[0]
        out[n] = [(float(s), [x1, y1, x2 - x1, y2 - y1]) for s, (x1, y1, x2, y2) in zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
    return out


def centre(b):
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def partner(box, others):
    """best-scoring other detection whose centre is within one box length of this box's centre -> score, or 0"""
    cx, cy = centre(box)
    best = 0.0
    for s, b in others:
        ox, oy = centre(b)
        if np.hypot(cx - ox, cy - oy) <= max(box[2], box[3]) and s > best:
            best = s
    return best


def combine(rule, ir, rgb):
    if rule == "ir":
        return list(ir)
    if rule == "rgb":
        return list(rgb)
    out = []
    for s, b in ir:
        c = partner(b, rgb)
        if rule.startswith("avg") and "+rgb" not in rule:
            w = float(rule[3:]); out.append(((1 - w) * s + w * c, b))
        elif rule == "geo":
            out.append((float(np.sqrt(s * max(c, 0.02))), b))
        elif rule == "max":
            out.append((max(s, c), b))
        elif rule == "avg0.5+rgb":
            out.append((0.5 * s + 0.5 * c, b))
    if rule == "avg0.5+rgb":
        for s, b in rgb:
            if partner(b, ir) == 0.0:
                out.append((0.5 * s, b))
    return out


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])); i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def score(names, gts, preds):
    images = [dict(id=i, width=W, height=H) for i, _ in enumerate(names, 1)]
    anns = [dict(id=i, image_id=i, category_id=1, bbox=gts[n], area=gts[n][2] * gts[n][3], iscrowd=0) for i, n in enumerate(names, 1)]
    dets = [dict(image_id=i, category_id=1, bbox=b, score=float(s)) for i, n in enumerate(names, 1) for s, b in preds[n]]
    gt = COCO(); gt.dataset = dict(images=images, annotations=anns, categories=[dict(id=1, name="drone")]); gt.createIndex()
    ev = COCOeval(gt, gt.loadRes(dets), "bbox"); ev.params.useCats = 1
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        ev.evaluate(); ev.accumulate(); ev.summarize()
    hits, fas = [], []
    for i, n in enumerate(names, 1):
        matched = False
        for s, b in sorted(preds[n], key=lambda z: -z[0]):
            if not matched and iou(b, gts[n]) >= 0.5:
                hits.append(s); matched = True
            else:
                fas.append(s)
        if not matched:
            hits.append(0.0)
    fas, hits = np.array(fas), np.array(hits)
    thr = 1.1
    for t in np.sort(np.unique(fas))[::-1]:
        if (fas >= t).sum() / len(names) <= 0.05:
            thr = t
        else:
            break
    return ev.stats[0], ev.stats[1], ev.stats[2], float((hits >= thr).mean()) if thr <= 1 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val")
    ap.add_argument("--ir", required=True); ap.add_argument("--rgb", required=True)
    ap.add_argument("--rule", nargs="*", default=None, help="rules to score (default: all)")
    a = ap.parse_args()
    base = data_dir(None) / "uav-cb"
    names = [Path(l).stem for l in (base / "rgb_own" / f"{a.split}.txt").read_text().split()]       # pictures with an RGB box (2 val pictures have none)
    gts = {}
    for n in names:
        xc, yc, w, h = (float(v) for v in (base / "fusion" / "labels" / a.split / f"{n}.txt").read_text().split()[1:5])
        gts[n] = [(xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H]
    ir, rgb = predict(a.ir, "ir", names, base, a.split), predict(a.rgb, "rgb_own", names, base, a.split)
    rules = a.rule or ["ir", "rgb", "avg0.3", "avg0.5", "geo", "max", "avg0.5+rgb"]
    print(f"\n{a.split}: {len(names)} pictures, IR model {a.ir}, RGB model {a.rgb}")
    print(f"{'rule':14s} {'AP':>6} {'AP50':>6} {'AP75':>6} {'R@.05FA':>8}")
    for r in rules:
        res = score(names, gts, {n: combine(r, ir[n], rgb[n]) for n in names})
        print(f"{r:14s} " + " ".join(f"{v:6.3f}" for v in res[:3]) + f" {res[3]:8.3f}")


if __name__ == "__main__":
    main()
