"""Make the RGB-only and IR-only versions of the UAV-CB fusion set (3-channel pictures, same split, same labels).

    python tools/make_uavcb_variants.py [--root <data>/uav-cb] [--workers 8]

Reads <root>/fusion/{images,labels}/<split>/ (4-channel PNG, R G B IR, from tools/convert_uavcb.py) and writes
<root>/rgb/ and <root>/ir/, each with images/<split>/<name>.png (3 channels, saved the way cv2 and Ultralytics expect),
labels/<split>/<name>.txt (a COPY, not a link: Ultralytics writes a label cache next to the labels, and jobs that share one
cache crash), <split>.txt lists and a yaml (3 channels, one class). IR is repeated into three channels.
"""

import argparse
import shutil
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from common import data_dir


def work(a):
    p, root, split = a
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)          # R, G, B, IR as stored
    name = p.stem
    for kind in ("rgb", "ir"):
        out = root / kind / "images" / split / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        pic = np.ascontiguousarray(im[:, :, [2, 1, 0]]) if kind == "rgb" else np.ascontiguousarray(np.repeat(im[:, :, 3:4], 3, axis=2))
        cv2.imwrite(str(out), pic)                          # BGR array for rgb: reads back correctly as R, G, B
        lab = root / kind / "labels" / split
        lab.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / "fusion" / "labels" / split / f"{name}.txt", lab / f"{name}.txt")
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="UAV-CB data folder (default: $EMBML_DATA/uav-cb)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    root = Path(a.root) if a.root else data_dir(None) / "uav-cb"
    for split in ("train", "val", "test"):
        files = sorted((root / "fusion" / "images" / split).glob("*.png"))
        with Pool(a.workers) as pool:
            names = pool.map(work, [(p, root, split) for p in files], chunksize=20)
        for kind in ("rgb", "ir"):
            (root / kind / f"{split}.txt").write_text("\n".join(f"./images/{split}/{n}.png" for n in names) + "\n")
        print(f"{split}: {len(names)} pictures", flush=True)
    for kind in ("rgb", "ir"):
        (root / kind / f"{kind}.yaml").write_text(f"# UAV-CB {kind}-only, official split, 3 channels, one class\npath: {root / kind}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: drone\n")


if __name__ == "__main__":
    main()
