"""Cap the drone-free training frames per scene (session) in a cross-validation split.

    python tools/make_cap.py cv1 300 --name cv1cap300            # splits cv1_f0..f2 -> cv1cap300_f0..f2

Why: in the cv1 folds 80% of the training frames have no drone, and some scenes hold thousands of them (S015 4,240, S033 3,313, S029 2,448,
S034 2,386). Hypothesis (untested): the model learns "this kind of scene = no drone" (for example daytime waterside, which in the S018 fold is only
ever drone-free). Capping the drone-free frames of each scene shifts the balance from about 4 drone-free frames per drone frame to about 1.

What it does, per fold: every frame that has a drone label (IR, metadata/frames.csv) stays; the drone-free frames of each session are cut to
at most N, evenly spaced over the session (deterministic, no random numbers). Validation and test lists are copied unchanged, so the
cap only changes what the model trains on. Writes <data>/rgbt-tiny/splits/<name>_f<k>/labels_v1/fusion/{train,val,test}.txt, fusion.yaml,
split_info.yaml, and splits/<name>_f<k>/assignment.csv (a copy of the source fold, so tools/evaluate_cv.py finds the validation scenes).
Anti-UAV lines (not in cv1) would be kept as they are.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="source tag, e.g. cv1 (splits <tag>_f0..f2)")
    ap.add_argument("cap", type=int, help="most drone-free frames kept per session")
    ap.add_argument("--name", required=True, help="new tag, e.g. cv1cap300")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--data")
    a = ap.parse_args()
    data = data_dir(a.data)
    meta = ROOT / "metadata"
    frames = pd.read_csv(meta / "frames.csv")
    pos = {(r.clip, int(r.frame)) for r in frames.itertuples() if r.n_drones_ir > 0}
    sess_of = dict(zip(*pd.read_csv(meta / "clips.csv")[["clip", "session"]].to_numpy().T))
    base = data / "rgbt-tiny" / "splits"
    for k in range(a.folds):
        src = base / f"{a.source}_f{k}" / "labels_v1" / "fusion"
        dst = base / f"{a.name}_f{k}" / "labels_v1" / "fusion"
        dst.mkdir(parents=True, exist_ok=True)
        lines = (src / "train.txt").read_text().split()
        info = []
        for i, line in enumerate(lines):
            p = Path(line)
            clip, frame = p.parent.name, int(p.stem)
            info.append((i, clip, frame, sess_of.get(clip)))
        keep = set()
        by_session = {}
        for i, clip, frame, s in info:
            if s is None or (clip, frame) in pos:
                keep.add(i)                      # drone frames, and lines of other datasets, stay
            else:
                by_session.setdefault(s, []).append(i)
        for s, idx in by_session.items():
            idx = sorted(idx, key=lambda j: (info[j][1], info[j][2]))
            if len(idx) <= a.cap:
                keep.update(idx)
            else:
                keep.update(idx[j] for j in sorted(set(np.linspace(0, len(idx) - 1, a.cap).round().astype(int))))
        (dst / "train.txt").write_text("\n".join(lines[i] for i in sorted(keep)) + "\n")
        for f in ("val.txt", "test.txt"):
            shutil.copy(src / f, dst / f)
        for f in ("fusion.yaml", "split_info.yaml"):
            t = (src / f).read_text().replace(f"{a.source}_f{k}", f"{a.name}_f{k}")
            (dst / f).write_text(t)
        out = ROOT / "splits" / f"{a.name}_f{k}"
        out.mkdir(exist_ok=True)
        shutil.copy(ROOT / "splits" / f"{a.source}_f{k}" / "assignment.csv", out / "assignment.csv")
        (out / "config.yaml").write_text(f"version: {a.name}_f{k}\nsource: {a.source}_f{k}\n"
                                         f"cap: {a.cap} drone-free frames per session, evenly spaced (tools/make_cap.py); drone frames, val and test unchanged\n")
        n_pos = sum(1 for i in keep if (info[i][1], info[i][2]) in pos)
        print(f"{a.name}_f{k}: train {len(lines)} -> {len(keep)} frames; drone frames {n_pos}, drone-free {len(keep) - n_pos}")


if __name__ == "__main__":
    main()
