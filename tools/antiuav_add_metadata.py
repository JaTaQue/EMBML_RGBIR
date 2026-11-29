"""Add the kept Anti-UAV v5 videos to the repo metadata tables (metadata/), after the RGBT-Tiny rows.

    python tools/antiuav_add_metadata.py [--data <data folder>] [--frames 12]

Why a new script: make_metadata.py and make_boxes_drone.py read the old Anti-UAV layout (anti-uav/yolo/, 192 videos) and
point at Metadata/ (capital M), which does not exist here. This one reads the v5 output instead
(<data>/anti-uav/{videos.csv, frames.csv, fusion_v5/}) and changes, in place, only Anti-UAV rows:
  clips.csv        one row per kept video (columns as in metadata/readme.md); old auav rows are replaced
  boxes_drone.csv  one IR row per drone box (RGB boxes do not exist: the RGB is the warped picture and has no own label)
  sessions.csv     n_clips, n_frames, n_drone_boxes of the A### sessions (other columns kept; sessions with no kept video get 0)
  info.yaml        auav entry and the build entries
drone_boxes_rgb of an auav clip = frames where the drone is also seen in RGB (frames.csv rgb_visible), not a box count.
Back up metadata/ first; the RGBT-Tiny rows are copied unchanged.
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
from make_boxes_drone import measure

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "metadata"
W, H = 640, 512


def brightness(video_dir, frames, n):
    cap = cv2.VideoCapture(str(video_dir / "visible.mp4"))
    idx = [int(frames[i]) for i in np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)]
    p25, mean = [], []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if ok:
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            p25.append(np.percentile(g, 25))
            mean.append(g.mean())
    return round(float(np.median(p25)), 1), round(float(np.median(mean)), 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data")
    p.add_argument("--frames", type=int, default=12)
    a = p.parse_args()
    root = data_dir(a.data) / "anti-uav"
    vids = pd.read_csv(root / "videos.csv")
    vids = vids[vids.kept == 1]
    fr = pd.read_csv(root / "frames.csv", dtype={"frame": str})
    ses = pd.read_csv(META / "sessions.csv")
    rec2s = {r: s.session for s in ses[ses.dataset == "auav"].itertuples() for r in s.recordings.split()}
    clips = pd.read_csv(META / "clips.csv")
    boxes = pd.read_csv(META / "boxes_drone.csv", dtype={"frame": str})
    clips, boxes = clips[clips.dataset != "auav"], boxes[boxes.dataset != "auav"]
    crow, brow = [], []
    for v in vids.itertuples():
        f = fr[fr.video == v.video]
        raw = next(root / "raw" / sp / v.video for sp in ("train", "val", "test") if (root / "raw" / sp / v.video).is_dir())
        d = f[f.drone_in_label == 1]
        sizes = []
        for r in d.itertuples():
            lines = (root / "fusion_v5" / "labels" / v.video / f"{r.frame}.txt").read_text().splitlines()
            ir = cv2.imread(str(root / "fusion_v5" / "images" / v.video / f"{r.frame}.png"), cv2.IMREAD_UNCHANGED)[:, :, 3]
            for n, l in enumerate(lines):
                c, xc, yc, w, h = l.split()
                xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
                box = (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)
                m = measure(ir, box, "ir")
                size = round(float(np.sqrt(w * h)), 2)
                sizes.append(size)
                brow.append({"box_id": f"auav/{v.video}/{r.frame}/ir/{n}", "dataset": "auav", "clip": v.video, "frame": r.frame, "modality": "ir",
                             "track_id": "NA", "x1": round(box[0], 2), "y1": round(box[1], 2), "x2": round(box[2], 2), "y2": round(box[3], 2),
                             "size_px": size, "ir_contrast": m[0], "ir_clutter": m[1], "rgb_contrast": "NA", "review": "not_reviewed"})
        b25, bm = brightness(raw, list(f.frame), a.frames)
        crow.append({"clip": v.video, "dataset": "auav", "recording": v.recording, "session": rec2s[v.recording], "n_frames": len(f),
                     "drone_boxes_ir": len(d), "drone_boxes_rgb": int((d.rgb_visible == 1).sum()),
                     "drone_size_median": round(float(np.median(sizes)), 2) if sizes else "NA", "n_plane": 0, "n_other_boxes": 0,
                     "brightness_p25": b25, "brightness_mean": bm, "align_err_px": v.residual_px})
    clips = pd.concat([clips, pd.DataFrame(crow)], ignore_index=True)
    boxes = pd.concat([boxes, pd.DataFrame(brow)], ignore_index=True)
    clips.to_csv(META / "clips.csv", index=False)
    boxes.to_csv(META / "boxes_drone.csv", index=False)
    # sessions counts for the A### sessions
    new = pd.DataFrame(crow)
    for i, s in ses[ses.dataset == "auav"].iterrows():
        c = new[new.session == s.session]
        ses.loc[i, ["n_clips", "n_frames", "n_drone_boxes"]] = [len(c), int(c.n_frames.sum()), int(c.drone_boxes_ir.sum())]
    ses.to_csv(META / "sessions.csv", index=False)
    info = yaml.safe_load(open(META / "info.yaml"))
    info["datasets"] = ["rgbt", "auav"]
    info["labels"]["auav"] = "v5 (own conversion, tools/antiuav_convert.py; IR box, class 5; unversioned)"
    now = datetime.date.today().isoformat()
    info["built"]["clips.csv"] = {"script": "tools/make_metadata.py (rgbt) + tools/antiuav_add_metadata.py (auav)", "date": now, "rows": len(clips)}
    info["built"]["boxes_drone.csv"] = {"script": "tools/make_boxes_drone.py (rgbt, labels v0) + tools/antiuav_add_metadata.py (auav, IR rows only)",
                                        "labels": info["built"]["boxes_drone.csv"].get("labels", "v0"), "date": now, "rows": len(boxes)}
    yaml.safe_dump(info, open(META / "info.yaml", "w"), sort_keys=False)
    # checks from metadata/readme.md
    assert set(boxes["clip"]) <= set(clips["clip"]), "box clip missing in clips.csv"
    assert set(clips.session) <= set(ses.session), "session missing"
    ok = boxes[boxes.dataset == "auav"].groupby("clip").size().to_dict()
    assert all(ok.get(r["clip"], 0) == r["drone_boxes_ir"] for r in crow), "box counts differ"
    print(f"clips.csv {len(clips)} rows ({len(crow)} auav), boxes_drone.csv {len(boxes)} rows ({len(brow)} auav), sessions updated; checks ok")


if __name__ == "__main__":
    main()
