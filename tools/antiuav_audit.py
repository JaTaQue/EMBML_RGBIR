"""Step 2: raw label audit of every Anti-UAV video (json labels + sampled IR pictures).

    python tools/antiuav_audit.py [--data <data folder>] [--workers 6]

Per video: frames with the drone in IR, in RGB, in both, only one; exist=1 with an unusable rect; degenerate
boxes (zero or negative size, no area inside the picture); box jumps between consecutive frames (centre
move > max(40 px, 4 x sqrt(w*h)) in IR; max(120 px, 4 x sqrt(w*h)) in RGB); box tightness on up to 8
sampled IR frames (tools/antiuav_lib.blob_iou), and the same measure on 600 RGBT-Tiny train drone boxes
(IR, v0 boxes of metadata/boxes_drone.csv) per size bin for comparison. Flags are reasons only: no video is
dropped here (the gates are in antiuav_register.py).

Writes <data>/anti-uav/prep/: audit_videos.csv (all videos), audit_flagged.csv (flagged, with reasons),
audit_rgbt_tightness.csv (reference), audit_summary.txt.
"""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from common import data_dir
from antiuav_lib import W, H, RGB_W, RGB_H, load, rect, list_videos, blob_iou

ROOT = Path(__file__).resolve().parents[1]
LOOSE_IOU = 0.15   # set from the RGBT-Tiny reference median (about 0.15, measured by this script); the first try 0.3 was above the RGBT-Tiny median itself
BINS = [(0, 6), (6, 8), (8, 12), (12, 20), (20, 40), (40, 1e9)]


def size_bin(s):
    return next(f"{a}-{b if b < 1e8 else 'inf'}" for a, b in BINS if a <= s < b)


def degenerate(r, w, h):
    x, y, bw, bh = r
    return bw <= 0 or bh <= 0 or min(x + bw, w) - max(x, 0) < 1 or min(y + bh, h) - max(y, 0) < 1


def jumps(js, scale):
    n = 0
    prev = None
    for i in range(len(js["exist"])):
        r = rect(js, i)
        if r and prev is not None and prev[0] == i - 1:
            p = prev[1]
            d = np.hypot((r[0] + r[2] / 2) - (p[0] + p[2] / 2), (r[1] + r[3] / 2) - (p[1] + p[3] / 2))
            if d > max(40 * scale, 4 * np.sqrt(max(r[2] * r[3], 0))):
                n += 1
        prev = (i, r) if r else None
    return n


def tight_frames(path, idx_boxes):
    """{frame: (iou, contrast)} for the wanted frames of the IR video."""
    cap = cv2.VideoCapture(str(path))
    out, want, i = {}, dict(idx_boxes), 0
    last = max(want) if want else -1
    while i <= last:
        if i in want:
            ok, im = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(cv2.resize(im, (W, H)), cv2.COLOR_BGR2GRAY)
            x, y, w, h = want[i]
            r = blob_iou(g, (max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)))
            if r:
                out[i] = r
        else:
            if not cap.grab():
                break
        i += 1
    cap.release()
    return out


def audit(job):
    sp, v, d = job
    ir, vi = load(d)
    n = min(len(ir["exist"]), len(vi["exist"]))
    a = dict(video=v, official_split=sp, n_frames=len(ir["exist"]), n_frames_rgb=len(vi["exist"]))
    ri = [rect(ir, i) for i in range(n)]
    rv = [rect(vi, i) for i in range(n)]
    a["n_ir"] = sum(1 for r in ri if r)
    a["n_rgb"] = sum(1 for r in rv if r)
    a["n_both"] = sum(1 for p, q in zip(ri, rv) if p and q)
    a["only_ir"] = a["n_ir"] - a["n_both"]
    a["only_rgb"] = a["n_rgb"] - a["n_both"]
    a["bad_rect_ir"] = sum(1 for i in range(n) if ir["exist"][i] and not ri[i])
    a["bad_rect_rgb"] = sum(1 for i in range(n) if vi["exist"][i] and not rv[i])
    a["degenerate_ir"] = sum(1 for r in ri if r and degenerate(r, W, H))
    a["degenerate_rgb"] = sum(1 for r in rv if r and degenerate(r, RGB_W, RGB_H))
    a["jumps_ir"], a["jumps_rgb"] = jumps(ir, 1), jumps(vi, 3)
    sz = [np.sqrt(r[2] * r[3]) for r in ri if r and r[2] > 0 and r[3] > 0]
    a["size_median_ir"] = round(float(np.median(sz)), 1) if sz else ""
    a["size_min_ir"] = round(float(min(sz)), 1) if sz else ""
    a["size_max_ir"] = round(float(max(sz)), 1) if sz else ""
    ok = [i for i, r in enumerate(ri) if r and not degenerate(r, W, H)]
    pick = [ok[int(k)] for k in np.linspace(0, len(ok) - 1, min(8, len(ok)))] if ok else []
    t = tight_frames(d / "infrared.mp4", {i: ri[i] for i in pick}) if pick else {}
    a["tight_n"] = len(t)
    a["tight_iou_median"] = round(float(np.median([x[0] for x in t.values()])), 3) if t else ""
    a["ir_contrast_median"] = round(float(np.median([x[1] for x in t.values()])), 1) if t else ""
    why = []
    if a["n_frames"] != a["n_frames_rgb"]:
        why.append("json lengths differ")
    if a["n_both"] < 20:
        why.append("under 20 frames with the drone in both")
    if a["n_ir"] and a["n_rgb"] < 0.5 * a["n_ir"]:
        why.append("drone in RGB in under half of the IR frames")
    if a["n_rgb"] and a["n_ir"] < 0.5 * a["n_rgb"]:
        why.append("drone in IR in under half of the RGB frames")
    if a["bad_rect_ir"] or a["bad_rect_rgb"]:
        why.append("exist=1 with an unusable rect")
    if a["degenerate_ir"] or a["degenerate_rgb"]:
        why.append("degenerate boxes")
    if a["jumps_ir"] >= 3:
        why.append("3 or more box jumps (IR)")
    if a["jumps_rgb"] >= 3:
        why.append("3 or more box jumps (RGB)")
    if a["n_ir"] == 0:
        why.append("no drone in IR at all")
    if t and a["tight_iou_median"] < LOOSE_IOU:
        why.append(f"loose box: median blob IoU under {LOOSE_IOU} (the RGBT-Tiny median)")
    a["flags"] = "; ".join(why)
    return a


def rgbt_reference(data, n=600):
    import pandas as pd
    asg = {r["clip"] for r in csv.DictReader(open(ROOT / "splits" / "v4" / "assignment.csv")) if r["dataset"] == "rgbt" and r["split"] == "train"}
    b = pd.read_csv(ROOT / "metadata" / "boxes_drone.csv", dtype={"frame": str})
    b = b[(b.dataset == "rgbt") & (b.modality == "ir") & b["clip"].isin(asg)]
    b = b.sample(min(n, len(b)), random_state=0)
    rows = []
    for r in b.itertuples():
        im = cv2.imread(str(data / "rgbt-tiny" / "raw" / "images" / r.clip / "01" / f"{r.frame}.jpg"), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        t = blob_iou(im, (r.x1, r.y1, r.x2, r.y2))
        rows.append(dict(clip=getattr(r, "clip"), frame=r.frame, size_px=r.size_px, size_bin=size_bin(r.size_px),
                         iou=round(t[0], 3) if t else "", contrast=round(t[1], 1) if t else ""))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    data = data_dir(a.data)
    prep = data / "anti-uav" / "prep"
    with Pool(a.workers) as pool:
        rows = pool.map(audit, list_videos(data), chunksize=4)
    with open(prep / "audit_videos.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fl = [r for r in rows if r["flags"]]
    with open(prep / "audit_flagged.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "official_split", "flags"])
        w.writeheader()
        w.writerows({k: r[k] for k in ("video", "official_split", "flags")} for r in fl)
    ref = rgbt_reference(data)
    with open(prep / "audit_rgbt_tightness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ref[0]))
        w.writeheader()
        w.writerows(ref)
    import collections
    reason = collections.Counter(x for r in fl for x in r["flags"].split("; "))
    out = [f"videos {len(rows)}, flagged {len(fl)}", "flag counts:"] + [f"  {k}: {v}" for k, v in reason.most_common()]
    out.append("RGBT-Tiny train drones, median blob IoU by size bin (n with a blob):")
    for _, bn in [(0, b) for b in sorted({r['size_bin'] for r in ref})]:
        v = [r["iou"] for r in ref if r["size_bin"] == bn and r["iou"] != ""]
        out.append(f"  {bn}: {np.median(v):.3f} (n {len(v)})" if v else f"  {bn}: none")
    av = [r for r in rows if r["tight_iou_median"] != ""]
    out.append(f"Anti-UAV videos, median of video medians of blob IoU: {np.median([r['tight_iou_median'] for r in av]):.3f} (n {len(av)})")
    (prep / "audit_summary.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
