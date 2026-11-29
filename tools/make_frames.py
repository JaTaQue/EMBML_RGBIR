"""Build metadata/frames.csv (one row per RGBT-Tiny IR frame) and add IR level columns to clips.csv.

    python tools/make_frames.py [--data <data folder>]

Run after make_metadata.py and make_boxes_drone.py (it counts the drones per frame from boxes_drone.csv).
Why: the IR level of a frame is a property of the frame, not of a box, and the frames without a drone are the ones where
false alarms happen, so it has its own table. Link to the other tables by clip and frame:

  sessions.csv (session) <- clips.csv (clip, session) <- frames.csv (clip, frame) <- boxes_drone.csv (clip, frame)

frames.csv columns (all frames of all RGBT-Tiny clips, IR pictures read from <data>/rgbt-tiny/raw/images/<clip>/01/):
  clip, frame           frame is an integer (00012.jpg is 12), as in boxes_drone.csv and the prediction csv files
  ir_mean, ir_std       mean and standard deviation of the grey IR picture (0-255)
  ir_range              99th minus 1st percentile of the IR grey values: the contrast the picture has to spend on everything
  n_drones_ir, n_drones_rgb   drone boxes of the frame in the IR and in the RGB labels (from boxes_drone.csv)
clips.csv gets, in place (the Anti-UAV rows get NA): ir_mean (mean of the frame means), ir_drift (standard deviation of the
frame means inside the clip: the camera auto gain moves the IR level, see S026), ir_range (median of ir_range).
The number of frames per clip must equal n_frames in clips.csv, else the script stops.
"""

import argparse
import csv
import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "metadata" if (ROOT / "metadata").exists() else ROOT / "Metadata"
NEW = ["ir_mean", "ir_drift", "ir_range"]


def level(img):
    """(mean, std, 99th - 1st percentile) of a uint8 picture, percentiles from the histogram."""
    hist = np.bincount(img.ravel(), minlength=256)
    cdf = np.cumsum(hist) / img.size
    return round(float(img.mean()), 1), round(float(img.std()), 1), int(np.searchsorted(cdf, 0.99) - np.searchsorted(cdf, 0.01))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", help="data folder (else the EMBML_DATA environment variable)")
    a = p.parse_args()
    raw = data_dir(a.data) / "rgbt-tiny" / "raw" / "images"
    clips = pd.read_csv(META / "clips.csv", dtype=str, keep_default_na=False)
    boxes = pd.read_csv(META / "boxes_drone.csv", usecols=["dataset", "clip", "frame", "modality"])
    boxes = boxes[boxes.dataset == "rgbt"]
    n_box = boxes.groupby(["clip", "frame", "modality"]).size().unstack(fill_value=0)

    rows = []
    for c in clips[clips.dataset == "rgbt"].itertuples():
        files = sorted((raw / c.clip / "01").glob("*.jpg"))
        if len(files) != int(c.n_frames):
            raise SystemExit(f"{c.clip}: {len(files)} IR pictures, {c.n_frames} in clips.csv")
        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise SystemExit(f"cannot read {f}")
            fr = int(f.stem)
            key = (c.clip, fr)
            got = n_box.loc[key] if key in n_box.index else {}
            rows.append([c.clip, fr, *level(img), int(got.get("ir", 0)), int(got.get("rgb", 0))])
        print(f"{c.clip}: {len(files)} frames", end="\r", flush=True)
    fr = pd.DataFrame(rows, columns=["clip", "frame", "ir_mean", "ir_std", "ir_range", "n_drones_ir", "n_drones_rgb"])
    fr.to_csv(META / "frames.csv", index=False)

    g = fr.groupby("clip")
    summary = pd.DataFrame({"ir_mean": g.ir_mean.mean().round(1), "ir_drift": g.ir_mean.std(ddof=0).round(2),
                            "ir_range": g.ir_range.median()})
    clips = clips.drop(columns=[c for c in NEW if c in clips.columns])
    for col in NEW:
        clips[col] = clips["clip"].map(summary[col]).map(lambda v: "NA" if pd.isna(v) else v)
    clips.to_csv(META / "clips.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    info_path = META / "info.yaml"
    info = yaml.safe_load(info_path.read_text())
    info["built"]["frames.csv"] = {"script": "tools/make_frames.py (rgbt only; also adds ir_mean, ir_drift, ir_range to clips.csv)",
                                   "date": datetime.date.today().isoformat(), "rows": len(fr)}
    with open(info_path, "w") as f:
        f.write("# Which label version the label-dependent tables in this folder were built from. Written by\n"
                "# tools/make_metadata.py (it clears the entry of boxes_drone.csv) and tools/make_boxes_drone.py.\n")
        yaml.safe_dump(info, f, sort_keys=False)
    print(f"\nframes.csv: {len(fr)} rows, {len(summary)} clips; clips.csv has {', '.join(NEW)}")


if __name__ == "__main__":
    main()
