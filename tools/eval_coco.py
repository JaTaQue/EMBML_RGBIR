"""COCO AP (pycocotools) of UAV-CB runs on one split, plus recall at fixed false alarms per picture and the model cost.

    export EMBML_DATA=<your data folder>   # holds uav-cb/
    python tools/eval_coco.py --split test fusion_uavcb_e30_s0:fusion ir_uavcb_e30_s0:ir rgb_own_uavcb_e30_s0:rgb_own

Each argument is <run>:<set>, where <set> is a folder of <data>/uav-cb (fusion, ir, rgb, rgb_own) with <split>.txt, images/ and labels/.
The weights are best.pt (chosen on val by Ultralytics), so a split other than val is not used for choosing anything.
The ground truth is the label file of that set (the box of the modality the model sees), in 640 x 512 pixels.

With --csv the same numbers are appended to a table (results/test_metrics.csv).
Output per run: AP, AP50, AP75, AP small / medium / large (COCO, pycocotools: area < 32^2, < 96^2 px^2), recall at 0.05 and 0.2 false alarms per
picture (a hit = IoU >= 0.5; one drone per picture), parameters, GFLOPs and ms per picture (GPU, batch 1, includes pre and post processing).
Predictions are kept at confidence >= 0.001, NMS IoU 0.6, at most 300 boxes, imgsz 640.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 512


def load(path, kind):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if kind == "fusion":
        return img                       # R G B IR as stored, the training order
    return img                           # 3-channel PNGs written for cv2 (BGR array), as in training


def gt_box(label):
    xc, yc, w, h = (float(v) for v in Path(label).read_text().split()[1:5])
    return (xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    ix, iy = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def gflops(net, channels):
    """GFLOPs (2 x MACs) of one forward pass at 640 x 512 with `channels` input channels (4 for the fusion models, which also covers the
    two-backbone mid-fusion model; a 3-channel probe would count only one path of it)."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    net = net.eval()
    x = torch.zeros(1, channels, H, W, device=next(net.parameters()).device, dtype=next(net.parameters()).dtype)
    with FlopCounterMode(display=False) as f, torch.no_grad():
        net(x)
    return f.get_total_flops() / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="0")
    ap.add_argument("--csv", help="append one row per run to this csv (results/test_metrics.csv); never edit a row, add a new run instead")
    a = ap.parse_args()
    base = data_dir(None) / "uav-cb"
    table = []
    for spec in a.runs:
        run, sset = spec.split(":")
        files = [(base / sset / l).resolve() if False else (base / sset / l[2:]) for l in (base / sset / f"{a.split}.txt").read_text().split()]
        kind = "fusion" if sset == "fusion" else "rgb3"
        model = YOLO(ROOT / "runs" / run / "weights" / "best.pt")
        images, anns, dets, tms = [], [], [], []
        for i, p in enumerate(files, 1):
            x, y, w, h = gt_box(str(p).replace("/images/", "/labels/").replace(".png", ".txt"))
            images.append(dict(id=i, width=W, height=H))
            anns.append(dict(id=i, image_id=i, category_id=1, bbox=[x, y, w, h], area=w * h, iscrowd=0))
            img = load(p, kind)
            t0 = time.time()
            r = model.predict(img, imgsz=640, conf=0.001, iou=0.6, max_det=300, verbose=False, device=a.device)[0]
            tms.append(time.time() - t0)
            for s, xy in zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                dets.append(dict(image_id=i, category_id=1, bbox=[xy[0], xy[1], xy[2] - xy[0], xy[3] - xy[1]], score=float(s)))
        gt = COCO()
        gt.dataset = dict(images=images, annotations=anns, categories=[dict(id=1, name="drone")])
        gt.createIndex()
        res = gt.loadRes(dets) if dets else COCO()
        ev = COCOeval(gt, res, "bbox")
        ev.evaluate(); ev.accumulate()
        print(f"\n=== {run} on {a.split} ({len(files)} pictures, {len(dets)} boxes) ===")
        ev.summarize()
        st = ev.stats
        # recall at fixed false alarms per picture
        best = {}
        for d in dets:
            best.setdefault(d["image_id"], []).append(d)
        hit_conf, fa_conf = [], []
        for an in anns:
            ds = sorted(best.get(an["image_id"], []), key=lambda d: -d["score"])
            matched = False
            for d in ds:
                if not matched and iou(d["bbox"], an["bbox"]) >= 0.5:
                    hit_conf.append(d["score"]); matched = True
                else:
                    fa_conf.append(d["score"])
            if not matched:
                hit_conf.append(0.0)
        fa_conf, hit_conf = np.array(fa_conf), np.array(hit_conf)
        rec = {}
        for fa in (0.05, 0.2):
            thr = 1.1
            for t in np.sort(np.unique(fa_conf))[::-1]:
                if (fa_conf >= t).sum() / len(files) <= fa:
                    thr = t
                else:
                    break
            rec[fa] = float((hit_conf >= thr).mean()) if thr <= 1 else 0.0
        n_par = sum(p.numel() for p in model.model.parameters())
        gf = gflops(model.model, 4 if sset == "fusion" else 3)
        table.append((run, sset, st[0], st[1], st[2], st[3], st[4], st[5], rec[0.05], rec[0.2], n_par / 1e6, gf, 1000 * float(np.median(tms[3:]))))
    print(f"\n{'run':28s} {'AP':>6} {'AP50':>6} {'AP75':>6} {'APs':>6} {'APm':>6} {'APl':>6} {'R@.05FA':>8} {'R@.2FA':>7} {'Mpar':>6} {'GFLOPs':>7} {'ms':>6}")
    for r in table:
        print(f"{r[0]:28s} " + " ".join(f"{v:6.3f}" for v in r[2:8]) + f" {r[8]:8.3f} {r[9]:7.3f} {r[10]:6.2f} {r[11]:7.1f} {r[12]:6.1f}")
    if a.csv:
        import csv
        out = Path(a.csv)
        new = not out.exists()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["run", "split", "set", "AP", "AP50", "AP75", "APs", "APm", "APl", "recall_at_0.05FA", "recall_at_0.2FA", "params_M", "GFLOPs_640x512", "ms_per_picture_laptop_gpu"])
            for r in table:
                w.writerow([r[0], a.split, r[1]] + [round(float(v), 4) for v in r[2:]])


if __name__ == "__main__":
    main()
