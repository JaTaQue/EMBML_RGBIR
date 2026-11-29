"""Step 6 and 7 input: per-box and per-frame tables of the v5 TRAIN set (RGBT-Tiny train + kept Anti-UAV).

    python tools/antiuav_metadata.py [--data <data folder>] [--workers 6]

RGBT-Tiny: labels v1 (fusion_v1/labels) of the v4 train clips; Anti-UAV: fusion_v5/labels. For every drone box:
size (sqrt(w*h), px on 640x512), aspect (w/h), IR contrast and IR clutter (same definition as
tools/make_boxes_drone.py, read from channel 3 of the 4-channel PNG), whether the drone also has an RGB box
(RGBT-Tiny: metadata/boxes_drone.csv, v0 RGB rows of the same frame; Anti-UAV: frames.csv rgb_visible), the
session, light, scene and background (metadata/sessions.csv; Anti-UAV session = the recording), and the
other classes in the frame. Nothing from val or test is read.

Writes <data>/anti-uav/metadata_v5/: boxes_train.csv (one row per drone box), frames_train.csv (one row per
train frame), clips_auav.csv (one row per kept Anti-UAV video).
"""

import argparse
import csv
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import data_dir
from make_boxes_drone import measure

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["ship", "car", "cyclist", "pedestrian", "bus", "drone", "plane"]
W, H = 640, 512


def one(job):
    ds, clip, png, label = job
    lines = [l.split() for l in Path(label).read_text().splitlines() if l.strip()]
    cls = Counter(NAMES[int(l[0])] for l in lines)
    boxes = []
    if cls["drone"]:
        ir = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)[:, :, 3]
        for n, l in enumerate(lines):
            if int(l[0]) != 5:
                continue
            xc, yc, w, h = (float(v) for v in l[1:])
            b = ((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H)
            c = measure(ir, b, "ir")
            boxes.append(dict(dataset=ds, clip=clip, frame=Path(png).stem, line=n, w=round(w * W, 2), h=round(h * H, 2),
                              size_px=round(float(np.sqrt(w * W * h * H)), 2), aspect=round(w * W / (h * H), 3),
                              ir_contrast=c[0], ir_clutter=c[1]))
    return dict(dataset=ds, clip=clip, frame=Path(png).stem, **{f"n_{k}": cls[k] for k in NAMES}), boxes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    data = data_dir(a.data)
    root = data / "anti-uav"
    out = root / "metadata_v5"
    out.mkdir(exist_ok=True)
    asg = list(csv.DictReader(open(ROOT / "splits" / "v5" / "assignment.csv")))
    jobs = []
    for r in asg:
        if r["split"] != "train":
            continue
        if r["dataset"] == "rgbt":
            ld = data / "rgbt-tiny" / "fusion_v1" / "labels" / r["clip"]
            img = data / "rgbt-tiny" / "fusion" / "images" / r["clip"]
        else:
            ld, img = root / "fusion_v5" / "labels" / r["clip"], root / "fusion_v5" / "images" / r["clip"]
        jobs += [(r["dataset"], r["clip"], img / (f.stem + ".png"), f) for f in sorted(ld.glob("*.txt"))]
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs, chunksize=64)
    frames = pd.DataFrame([r[0] for r in res])
    boxes = pd.DataFrame([b for r in res for b in r[1]])
    # session, light, scene
    ses = pd.read_csv(ROOT / "metadata" / "sessions.csv")
    clips = pd.read_csv(ROOT / "metadata" / "clips.csv")
    cr = clips[clips.dataset == "rgbt"]
    c2s = dict(zip(cr["clip"], cr["session"]))
    rec2s = {rec: r.session for r in ses[ses.dataset == "auav"].itertuples() for rec in r.recordings.split()}
    info = ses.set_index("session")[["light", "scene_type", "background"]]
    vids = pd.read_csv(root / "videos.csv")
    v2rec = dict(zip(vids.video, vids.recording))
    def session(ds, clip):
        return c2s[clip] if ds == "rgbt" else rec2s[v2rec[clip]]
    for t in (frames, boxes):
        t["session"] = [session(d, c) for d, c in zip(t["dataset"], t["clip"])]
        t["light"] = t.session.map(info.light)
        t["scene_type"] = t.session.map(info.scene_type)
        t["background"] = t.session.map(info.background)
    # RGB visibility
    fa = pd.read_csv(root / "frames.csv", dtype={"frame": str})
    vis_auav = {(r.video, r.frame): r.rgb_visible for r in fa.itertuples() if r.drone_in_label}
    bd = pd.read_csv(ROOT / "metadata" / "boxes_drone.csv", dtype={"frame": str})
    rgb_frames = set(zip(bd[(bd.dataset == "rgbt") & (bd.modality == "rgb")]["clip"], bd[(bd.dataset == "rgbt") & (bd.modality == "rgb")]["frame"]))
    boxes["rgb_visible"] = [int(vis_auav[(c, f)]) if d == "auav" else int((c, f) in rgb_frames)
                            for d, c, f in zip(boxes["dataset"], boxes["clip"], boxes["frame"])]
    fr = frames.set_index(["dataset", "clip", "frame"])
    for k in ("plane", "pedestrian", "car", "cyclist", "bus", "ship"):
        boxes[f"frame_n_{k}"] = [fr.loc[(d, c, f), f"n_{k}"] for d, c, f in zip(boxes["dataset"], boxes["clip"], boxes["frame"])]
    boxes["contrast_num"] = pd.to_numeric(boxes.ir_contrast, errors="coerce")
    boxes.to_csv(out / "boxes_train.csv", index=False)
    frames.to_csv(out / "frames_train.csv", index=False)
    cl = []
    for r in vids[vids.kept == 1].itertuples():
        b = boxes[(boxes["dataset"] == "auav") & (boxes["clip"] == r.video)]
        f = frames[(frames["dataset"] == "auav") & (frames["clip"] == r.video)]
        s = rec2s[r.recording]
        cl.append(dict(clip=r.video, dataset="auav", recording=r.recording, session=s, light=info.light[s], scene_type=info.scene_type[s],
                       background=info.background[s], n_frames=len(f), drone_boxes_ir=len(b),
                       drone_size_median=round(b.size_px.median(), 1) if len(b) else "NA", scale=r.scale, residual_px=r.residual_px,
                       official_split=r.official_split, challenge_tags=r.challenge_tags))
    pd.DataFrame(cl).to_csv(out / "clips_auav.csv", index=False)
    print(f"frames {len(frames)}, drone boxes {len(boxes)} -> {out}")
    print(boxes.groupby("dataset").size().to_dict())


if __name__ == "__main__":
    main()
