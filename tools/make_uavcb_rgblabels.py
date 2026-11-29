"""RGB-only labels for UAV-CB: the RGB box of each pair (visible/*.json), mapped into the 640 x 512 frame with the same map as the RGB picture.

    python tools/make_uavcb_rgblabels.py [--root <data>/uav-cb]

Why: tools/convert_uavcb.py writes the THERMAL box as the label. The RGB picture is only coarsely registered to the thermal one (centre gap about
8 px median, 25 px at the 90th percentile, drones about 28 px), so an RGB-only model trained on the thermal box is trained on a box that is beside
the drone. The authors give a box per modality; for an RGB-only model the RGB box is the right label.

Writes <root>/rgb_own/{labels/<split>/<name>.txt, <split>.txt, rgb_own.yaml}. The pictures are the ones of <root>/rgb (3 channels); on the HPC
copy them with  cp -al rgb/images rgb_own/images  (hard links, nothing is duplicated). A pair whose mapped RGB box is outside the frame or smaller
than 1 px is left out of the list (counted below).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from common import data_dir

W, H = 640, 512


def box(path):
    pts = np.array(json.load(open(path))["shapes"][0]["points"], float)
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="UAV-CB data folder (default: $EMBML_DATA/uav-cb)")
    a = ap.parse_args()
    root = Path(a.root) if a.root else data_dir(None) / "uav-cb"
    M = json.load(open(root / "fusion" / "rgb2ir.json"))
    ax, bx = M["x"]; ay, by = M["y"]
    out = root / "rgb_own"
    for split in ("train", "val", "test"):
        names, dropped, shifts = [], 0, []
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for line in (root / "split" / f"{split}_pairs.txt").read_text().splitlines():
            if not line.strip():
                continue
            v, t = line.split()
            cat, _, uav, frame = Path(v).stem.split("_")
            name = f"{cat}_{uav}_{frame}"
            bv = box(root / "data" / v.split("/", 1)[1].replace(".jpg", ".json"))
            bt = box(root / "data" / t.split("/", 1)[1].replace(".jpg", ".json"))
            x1, y1, x2, y2 = bv[0] * ax + bx, bv[1] * ay + by, bv[2] * ax + bx, bv[3] * ay + by
            cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
            if cx2 - cx1 < 1 or cy2 - cy1 < 1:
                dropped += 1
                continue
            shifts.append(np.hypot((x1 + x2) / 2 - (bt[0] + bt[2]) / 2, (y1 + y2) / 2 - (bt[1] + bt[3]) / 2))
            (out / "labels" / split / f"{name}.txt").write_text(f"0 {(cx1 + cx2) / 2 / W:.6f} {(cy1 + cy2) / 2 / H:.6f} {(cx2 - cx1) / W:.6f} {(cy2 - cy1) / H:.6f}\n")
            names.append(name)
        (out / f"{split}.txt").write_text("\n".join(f"./images/{split}/{n}.png" for n in names) + "\n")
        print(f"{split}: {len(names)} pairs, {dropped} left out (RGB box outside the frame); RGB box centre vs thermal box centre: median {np.median(shifts):.1f} px")
    (out / "rgb_own.yaml").write_text(f"# UAV-CB rgb-only with the RGB boxes, official split, 3 channels, one class\npath: {out}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: drone\n")


if __name__ == "__main__":
    main()
