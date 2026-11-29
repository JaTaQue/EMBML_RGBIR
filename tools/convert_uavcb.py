"""Convert UAV-CB (RGB-T, one drone per image) to 4-channel PNGs (R, G, B, IR) and YOLO labels, official split.

    python tools/convert_uavcb.py [--src <data>/uav-cb/data] [--split <data>/uav-cb/split] [--out <data>/uav-cb/fusion] [--workers 6]

Input : <src>/<category>/{visible,thermal}/<category>_{visible,thermal}_<uav>_<frame>.{jpg,json}  (LabelMe boxes per modality)
        <split>/{train,val,test}_pairs.txt   (the official split of the authors, UAV-CB_split.zip from their repo)
Output: <out>/images/<split>/<name>.png, <out>/labels/<split>/<name>.txt, <out>/<split>.txt lists (relative paths), <out>/fusion.yaml,
        <out>/rgb2ir.json (the fitted RGB -> thermal map), <out>/pairs.csv.
        name = <category>_<uav>_<frame>. One class: 0 = drone. The label is the THERMAL box (as in the other fusion sets of this project).

RGB registration: the authors only "coarsely register RGB to the thermal field of view via cropping, followed by resizing to 640 x 512".
We do the same with one fixed affine map  x' = ax x + bx, y' = ay y + by  (RGB 1920 x 1080 -> thermal 640 x 512), fitted by least squares
(3 rounds of 3-sigma trimming) on the box centres of the TRAIN pairs only. The RGB is blurred (sigma 0.4 / scale) before warping. Where the warped RGB does not cover the thermal frame the picture is black. The pairs stay misregistered by a few
px up to 20 px (median about 8 px on 28 px drones): this is how the dataset is built, not a conversion error.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from common import data_dir

W, H = 640, 512


def box(path):
    pts = np.array(json.load(open(path))["shapes"][0]["points"], float)
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def parse(line):
    v, t = line.split()
    cat, _, uav, frame = Path(v).stem.split("_")
    return dict(cat=cat, uav=uav, frame=frame, name=f"{cat}_{uav}_{frame}", v=v, t=t)


def fit_map(pairs, src):
    cv_, ct_ = [], []
    for p in pairs:
        bv = box(src / p["v"].split("/", 1)[1].replace(".jpg", ".json"))
        bt = box(src / p["t"].split("/", 1)[1].replace(".jpg", ".json"))
        cv_.append([(bv[0] + bv[2]) / 2, (bv[1] + bv[3]) / 2]); ct_.append([(bt[0] + bt[2]) / 2, (bt[1] + bt[3]) / 2])
    cv_, ct_ = np.array(cv_), np.array(ct_)
    coef = []
    for ax in (0, 1):
        A = np.stack([cv_[:, ax], np.ones(len(cv_))], 1)
        keep = np.ones(len(cv_), bool)
        for _ in range(3):
            c = np.linalg.lstsq(A[keep], ct_[keep, ax], rcond=None)[0]
            r = ct_[:, ax] - A @ c
            keep = np.abs(r) < 3 * 1.4826 * np.median(np.abs(r[keep])) + 1
        coef.append([float(c[0]), float(c[1])])
    return coef  # [[ax, bx], [ay, by]]


def work(a):
    p, src, out, split, M = a
    rel_v = p["v"].split("/", 1)[1]
    rel_t = p["t"].split("/", 1)[1]
    iv = cv2.imread(str(src / rel_v)); it = cv2.imread(str(src / rel_t), 0)
    if iv is None or it is None:
        return p["name"], None
    s = float(np.sqrt(M[0][0] * M[1][0]))
    iv = cv2.GaussianBlur(iv, (0, 0), 0.4 / s)
    Mat = np.float32([[M[0][0], 0, M[0][1]], [0, M[1][0], M[1][1]]])
    rgb = cv2.cvtColor(cv2.warpAffine(iv, Mat, (W, H), flags=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    it = cv2.resize(it, (W, H), interpolation=cv2.INTER_AREA) if it.shape[:2] != (H, W) else it
    png = np.dstack([rgb, it])
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / split / f"{p['name']}.png"), png)   # cv2 stores the slots as given: R, G, B, IR (as the other sets)
    bt = box(src / rel_t.replace(".jpg", ".json"))
    sx, sy = W / 640.0, H / 512.0
    x1, y1, x2, y2 = max(bt[0], 0), max(bt[1], 0), min(bt[2], W), min(bt[3], H)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return p["name"], None
    (out / "labels" / split / f"{p['name']}.txt").write_text(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
    return p["name"], (x2 - x1, y2 - y1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = data_dir(None) / "uav-cb"
    ap.add_argument("--src", default=str(root / "data"))
    ap.add_argument("--split", default=str(root / "split"))
    ap.add_argument("--out", default=str(root / "fusion"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    src, spl, out = Path(a.src), Path(a.split), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = {s: [parse(l) for l in (spl / f"{s}_pairs.txt").read_text().splitlines() if l.strip()] for s in ("train", "val", "test")}
    M = fit_map(pairs["train"], src)
    (out / "rgb2ir.json").write_text(json.dumps({"x": M[0], "y": M[1], "fitted_on": "train pairs only"}, indent=1))
    print(f"RGB -> thermal map (train pairs): x' = {M[0][0]:.4f} x + {M[0][1]:.1f}, y' = {M[1][0]:.4f} y + {M[1][1]:.1f}", flush=True)
    rows = ["split,name,category,uav,frame,box_w,box_h"]
    asg = ["dataset,clip,group,split"]
    for s, ps in pairs.items():
        with Pool(a.workers) as pool:
            res = pool.map(work, [(p, src, out, s, M) for p in ps], chunksize=20)
        ok = [(p, r) for p, (n, r) in zip(ps, res) if r is not None]
        lst = [f"./images/{s}/{p['name']}.png" for p, _ in ok]
        (out / f"{s}.txt").write_text("\n".join(lst) + "\n")
        rows += [f"{s},{p['name']},{p['cat']},{p['uav']},{p['frame']},{r[0]:.1f},{r[1]:.1f}" for p, r in ok]
        asg += [f"uavcb,{p['name']},{p['cat']}_{p['uav']},{s}" for p, _ in ok]
        print(f"{s}: {len(ok)} of {len(ps)} pairs converted", flush=True)
    (out / "pairs.csv").write_text("\n".join(rows) + "\n")
    repo = Path(__file__).resolve().parents[1] / "splits" / "official"      # the split as a table in git (small text files)
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "assignment.csv").write_text("\n".join(asg) + "\n")
    (repo / "config.yaml").write_text(
        "version: official\n"
        "dataset: uavcb\n"
        "source: the authors' split (UAV-CB_split.zip in https://github.com/hye999/UAV-CB), 6:2:2\n"
        "unit: picture; random inside each (category, drone model) block, NOT a split by place or flight\n"
        "group: category_uav (10 blocks, for reporting only; every block is in train, val and test, so the same places are in all three)\n"
        f"pictures: train {sum(1 for r in asg[1:] if r.endswith(',train'))}, val {sum(1 for r in asg[1:] if r.endswith(',val'))}, test {sum(1 for r in asg[1:] if r.endswith(',test'))}\n"
        "rgb_to_thermal_map: fitted on the train pairs only, see <data>/uav-cb/fusion/rgb2ir.json\n"
        "note: the frame ids were renumbered after hand selection, neighbouring ids are NOT neighbours in time\n")
    (out / "fusion.yaml").write_text(f"# UAV-CB, official split, 4 channels R G B IR, one class\npath: {out}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nchannels: 4\nnames:\n  0: drone\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
