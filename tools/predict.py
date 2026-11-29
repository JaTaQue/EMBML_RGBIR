"""Run a trained model on every frame of one split and save all predictions.

    export EMBML_DATA=~/ias0360/data
    python tools/predict.py fusion_v4_e30_s0 --split val
    python tools/predict.py rgb_v4_e30_s0 --split val --weights best

Reads runs/<run>/split_info.yaml (split version, image kind, label version), so the run decides
what the model gets as input. Frames come from the fusion list of the same split
(<data>/rgbt-tiny/splits/<v>/labels_<l>/fusion/<split>.txt, made by tools/build_lists.py with
--images fusion). Every kind is cut from the fusion PNGs (R, G, B, IR):
    fusion  all 4 channels, as stored (same as in training)
    rgb     channels R, G, B
    ir      the IR channel copied into 3 channels
so the three kinds see exactly the same frames. (Training used the JPGs for rgb and ir, so a
JPEG compression difference is possible.)

Writes runs/<run>/preds_<split>_<weights>[_<imgsz>].csv (no suffix for 640): clip, frame, cls, conf, x1, y1, x2, y2 (pixels).
It keeps every box with confidence >= 0.001, so the threshold can be chosen later by
tools/evaluate.py. Needs a GPU for speed but runs on the CPU too (--device cpu).
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]


def frame_list(data, info, split):
    """[(clip, frame, image path)] of one split, from the fusion list of that split."""
    lst = (data / "rgbt-tiny/splits" / info["split"] / f"labels_{info['labels']}" / "fusion" / f"{split}.txt")
    if not lst.exists():
        raise SystemExit(f"{lst} is missing: python tools/build_lists.py {info['split']} "
                         f"--images fusion --labels {info['labels']}")
    out = []
    for line in lst.read_text().split():
        path = (lst.parent / line).resolve()
        out.append((path.parent.name, path.stem, path))
    return out


def load(path, kind):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)  # R, G, B, IR as stored
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        raise SystemExit(f"not a 4-channel image: {path}")
    if kind == "fusion":
        return img  # Ultralytics does not flip 4 channels, so this is the training order
    if kind == "rgb":
        return np.ascontiguousarray(img[..., [2, 1, 0]])  # Ultralytics expects BGR and flips it to RGB
    return np.ascontiguousarray(np.repeat(img[..., 3:4], 3, axis=2))


def preds_path(run, split, weights, imgsz):
    tag = "" if imgsz == 640 else f"_{imgsz}"  # 640 keeps the plain name
    return run / f"preds_{split}_{weights}{tag}.csv"


def run_predict(run_name, split="val", weights="last", data=None, device="0", imgsz=640):
    """Predict every frame of one split and write the csv. Returns the csv path."""
    run = ROOT / "runs" / run_name
    info = yaml.safe_load((run / "split_info.yaml").read_text())
    kind = info["images"]
    frames = frame_list(data_dir(data), info, split)
    out = preds_path(run, split, weights, imgsz)
    print(f"{run_name}: {kind} input, labels {info['labels']}, {len(frames)} {split} frames, {weights}.pt, imgsz {imgsz}")

    model = YOLO(run / "weights" / f"{weights}.pt")
    t0 = time.time()
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "frame", "cls", "conf", "x1", "y1", "x2", "y2"])
        for i, (clip, frame, path) in enumerate(frames):
            r = model.predict(load(path, kind), imgsz=imgsz, conf=0.001, iou=0.6, max_det=300,
                              verbose=False, device=device)[0]
            b = r.boxes
            for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist()):
                w.writerow([clip, frame, int(c), round(s, 4)] + [round(v, 1) for v in xy])
            if i % 1000 == 0:
                print(f"  {i}/{len(frames)}  {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {out}  ({time.time() - t0:.0f}s)")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="run name (folder in runs/)")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--weights", default="last", choices=["last", "best"])
    p.add_argument("--data", help="data folder (default: environment variable EMBML_DATA)")
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()
    run_predict(a.run, a.split, a.weights, a.data, a.device, a.imgsz)


if __name__ == "__main__":
    main()
