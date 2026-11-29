"""Table of facts about every UAV-CB picture pair: split, background, drone model, box sizes and the RGB-IR box gap.

    export EMBML_DATA=<your data folder>   # holds uav-cb/ after tools/convert_uavcb.py and tools/make_uavcb_rgblabels.py
    python tools/make_uavcb_metadata.py            # writes metadata/pairs.csv

One row per pair, all in thermal-frame pixels (640 x 512): ir_* = the thermal box (the label of the IR and fusion models), rgb_* = the RGB box mapped
into the thermal frame with the fixed map of convert_uavcb.py (the label of the RGB-only model), size_px = longest side of the thermal box,
gap_px = distance between the two box centres (the misregistration of the pair; median about 8 px, drones median 28 px).
rgb_in_frame = 0 when the mapped RGB box lies outside the frame (those pairs have no RGB-only label). Joins to results on `name`.
"""
import argparse
import csv
from pathlib import Path

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 512


def read(path):
    xc, yc, w, h = (float(v) for v in Path(path).read_text().split()[1:5])
    return xc * W, yc * H, w * W, h * H


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    base = data_dir(None) / "uav-cb"
    out = ROOT / "metadata" / "pairs.csv"
    out.parent.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / "splits" / "official" / "assignment.csv")))
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "split", "category", "uav", "frame", "ir_xc", "ir_yc", "ir_w", "ir_h", "size_px", "rgb_xc", "rgb_yc", "rgb_w", "rgb_h", "gap_px", "rgb_in_frame"])
        for r in rows:
            n, split = r["clip"], r["split"]
            cat, uav, frame = n.split("_")
            ixc, iyc, iw, ih = read(base / "fusion" / "labels" / split / f"{n}.txt")
            rl = base / "rgb_own" / "labels" / split / f"{n}.txt"
            if rl.exists():
                rxc, ryc, rw, rh = read(rl)
                gap, inside = ((ixc - rxc) ** 2 + (iyc - ryc) ** 2) ** 0.5, 1
                vals = [f"{rxc:.1f}", f"{ryc:.1f}", f"{rw:.1f}", f"{rh:.1f}", f"{gap:.1f}", inside]
            else:
                vals = ["NA", "NA", "NA", "NA", "NA", 0]
            w.writerow([n, split, cat, uav, frame, f"{ixc:.1f}", f"{iyc:.1f}", f"{iw:.1f}", f"{ih:.1f}", f"{max(iw, ih):.1f}"] + vals)
    print(f"wrote {out} ({len(rows)} pairs)")


if __name__ == "__main__":
    main()
