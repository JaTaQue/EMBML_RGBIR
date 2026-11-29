"""Step 4: convert the kept Anti-UAV videos to 4-channel PNGs (R, G, B, IR) and YOLO labels, with provenance.

    python tools/antiuav_convert.py [--data <data folder>] [--workers 6] [--step 10]
    python tools/antiuav_convert.py --videos V1 V2 --out <scratch folder>      # again, for a reproducibility check

Needs <data>/anti-uav/videos.csv (tools/antiuav_register.py). Only videos with kept=1 are converted, with the
scale, tx, ty written there. Every --step-th frame (frame index % step == 0; 20 fps, so step 10 = 2 per second;
videos have at most 1000 frames, so at most 100 frames per video and no extra cap is needed, decision D12).

Per frame, in this order:
  - IR drone box unusable or degenerate after clipping to 640x512        -> dropped
  - drone in RGB only (IR has no box, RGB has)                           -> dropped (the label would be wrong)
  - IR drone box not fully inside the area the warped RGB covers         -> dropped (drone in the black part)
  - neither modality has the drone                                       -> kept, empty label (background)
  - otherwise kept; label = IR box clipped, class 5. Flags (kept, listed in frames.csv): drone not in RGB,
    box jump to a neighbouring frame, frame residual of the RGB-IR centre fit above 10 px.
The RGB picture is blurred (sigma 0.4/s px) then warped, IR = s*RGB + t, black outside (D12).

Writes <out>/images/<video>/<frame:05d>.png and <out>/labels/<video>/<frame:05d>.txt; default out =
<data>/anti-uav/fusion_v5, and then also <data>/anti-uav/{frames.csv, dropped_frames.csv, fusion_all.txt}.
With --out, only <out>/frames.csv and <out>/dropped_frames.csv are written besides the pictures.
"""

import argparse
import csv
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from common import data_dir
from antiuav_lib import DRONE, W, H, load, rect, valid_rgb_rect, centre

FRAME_RES_FLAG = 10.0


def yolo_box(r):
    """(x0, y0, x1, y1) clipped, or None if no area of at least 1 px is left."""
    x0, y0, x1, y1 = max(r[0], 0), max(r[1], 0), min(r[0] + r[2], W), min(r[1] + r[3], H)
    return None if (x1 - x0 < 1 or y1 - y0 < 1 or r[2] <= 0 or r[3] <= 0) else (x0, y0, x1, y1)


def jump(js, i, thr_scale=1):
    """True if the IR box moves more than max(40, 4 sqrt(wh)) px to the frame before or after."""
    r = rect(js, i)
    for j in (i - 1, i + 1):
        p = rect(js, j) if j >= 0 else None
        if r and p:
            d = np.hypot(*(np.array(centre(r)) - np.array(centre(p))))
            if d > max(40, 4 * np.sqrt(max(r[2] * r[3], 0))):
                return True
    return False


def convert_video(job):
    d, row, step, out = job
    v = row["video"]
    s, tx, ty = float(row["scale"]), float(row["tx"]), float(row["ty"])
    ir, vi = load(d)
    n = min(len(ir["exist"]), len(vi["exist"]))
    (out / "images" / v).mkdir(parents=True, exist_ok=True)
    (out / "labels" / v).mkdir(parents=True, exist_ok=True)
    M = np.float32([[s, 0, tx], [0, s, ty]])
    x0, y0, x1, y1 = valid_rgb_rect(s, tx, ty)
    cap_ir, cap_vi = cv2.VideoCapture(str(d / "infrared.mp4")), cv2.VideoCapture(str(d / "visible.mp4"))
    kept, dropped = [], []
    for i in range(n):
        if i % step:
            if not (cap_ir.grab() and cap_vi.grab()):
                break
            continue
        ok1, im_ir = cap_ir.read()
        ok2, im_vi = cap_vi.read()
        if not (ok1 and ok2):
            break
        ri, rv = rect(ir, i), rect(vi, i)
        bad_ir = ir["exist"][i] and not ri
        if bad_ir or (ri and yolo_box(ri) is None):
            dropped.append((v, i, "IR box unusable or degenerate"))
            continue
        if rv and not ri:
            dropped.append((v, i, "drone in RGB only: no IR box to label"))
            continue
        box = yolo_box(ri) if ri else None
        if box and not (box[0] >= x0 and box[1] >= y0 and box[2] <= x1 and box[3] <= y1):
            dropped.append((v, i, "drone in the black part of the warped RGB"))
            continue
        flags = []
        res = ""
        if ri:
            if not rv:
                flags.append("drone not labelled in RGB")
            else:
                c = np.array(centre(rv)) * s + [tx, ty]
                res = round(float(np.hypot(*(c - np.array(centre(ri))))), 3)
                if res > FRAME_RES_FLAG:
                    flags.append(f"frame residual {res:.1f} px")
            if jump(ir, i):
                flags.append("IR box jump to a neighbour frame")
        rgb = cv2.GaussianBlur(im_vi, (0, 0), 0.4 / s)
        rgb = cv2.warpAffine(rgb, M, (W, H))
        gray = cv2.cvtColor(cv2.resize(im_ir, (W, H)), cv2.COLOR_BGR2GRAY)
        png = np.dstack([cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), gray])
        name = f"{i:05d}"
        tmp = out / "images" / v / (name + ".tmp.png")
        cv2.imwrite(str(tmp), png)
        os.replace(tmp, out / "images" / v / (name + ".png"))
        line = ""
        size = ""
        if box:
            line = f"{DRONE} {(box[0] + box[2]) / 2 / W:.6f} {(box[1] + box[3]) / 2 / H:.6f} {(box[2] - box[0]) / W:.6f} {(box[3] - box[1]) / H:.6f}\n"
            size = round(float(np.sqrt((box[2] - box[0]) * (box[3] - box[1]))), 2)
        (out / "labels" / v / (name + ".txt")).write_text(line)
        kept.append(dict(video=v, frame=name, residual_px=res, drone_in_label=int(bool(box)), size_px=size,
                         in_valid_rgb=1 if box else "", rgb_visible=int(bool(rv)) if box else "",
                         flag=int(bool(flags)), flag_reason="; ".join(flags)))
    cap_ir.release()
    cap_vi.release()
    return kept, dropped


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--step", type=int, default=10)
    p.add_argument("--videos", nargs="+")
    p.add_argument("--out")
    a = p.parse_args()
    data = data_dir(a.data)
    root = data / "anti-uav"
    out = Path(a.out).resolve() if a.out else root / "fusion_v5"
    rows = [r for r in csv.DictReader(open(root / "videos.csv")) if r["kept"] == "1" and (not a.videos or r["video"] in a.videos)]
    folder = {r["video"]: None for r in rows}
    for sp in ("train", "val", "test"):
        for r in rows:
            if (root / "raw" / sp / r["video"]).is_dir():
                folder[r["video"]] = root / "raw" / sp / r["video"]
    out.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        res = pool.map(convert_video, [(folder[r["video"]], r, a.step, out) for r in rows], chunksize=1)
    kept = [k for r in res for k in r[0]]
    dropped = [k for r in res for k in r[1]]
    where = root if not a.out else out
    cols = ["video", "frame", "residual_px", "drone_in_label", "size_px", "in_valid_rgb", "rgb_visible", "flag", "flag_reason"]
    with open(where / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(kept)
    with open(where / "dropped_frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "frame", "reason"])
        w.writerows((v, f"{i:05d}", why) for v, i, why in dropped)
    if not a.out:
        (root / "fusion_all.txt").write_text("\n".join(str(out / "images" / k["video"] / f"{k['frame']}.png") for k in kept) + "\n")
    print(f"{len(rows)} videos: {len(kept)} frames kept ({sum(k['flag'] for k in kept)} flagged), {len(dropped)} dropped -> {out}")


if __name__ == "__main__":
    main()
