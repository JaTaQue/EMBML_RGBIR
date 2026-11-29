"""Copy-paste augmentation: put real drones (RGB and IR together) into drone-free pictures of other scenes.

    python tools/make_copypaste.py --fold 1 --n 5000 --tag cv1cp          # one cross-validation fold
    python tools/make_copypaste.py --fold 1 --n 40 --preview 8 --tag cvtest # a few pictures and a film strip, to look at

Why: in cross-validation the model sees only 3 to 4 drone scenes in training, and it learns the scenes instead of the drone
(drone recall 0.93 on scenes it trained on, 0.19 on new scenes). Here the same drones are shown on the backgrounds of ALL
training scenes, including the 20 or so drone-free ones, so a background no longer says "drone" or "no drone".

What it does, for one fold (splits/<source>_f<k>, only that fold's TRAIN clips are used, never its val or test clips):
  1. Drone bank. Every drone with an IR box and an RGB box (paired by track_id), size 5 to 14 px, from the train drone
     scenes, at most --per-scene per scene, and only drones that can be seen: the strongest IR deviation inside the box is at
     least --min-dev grey levels (a drone nobody can see would only add label noise). For each one a small patch (24 x 24 px) is cut from the IR picture around the IR box
     and from the RGB picture around the RGB box, so the real RGB-IR gap of that drone is kept. A patch is stored as the
     DEVIATION from its local background (pixel minus 13 x 13 median; for RGB only the brightness part, applied equally to R, G and B,
     because the colour of a 7 px drone is JPEG block noise) times a soft mask (the pixels that differ from the
     background, inside the box grown by 3 px). Pasting adds the deviation to the new background, so a bright IR drone
     and a dark RGB drone both work.
  2. Backgrounds. Train frames with no drone label, scene chosen uniformly (so every scene counts the same), then a random frame.
  3. Paste. The drone SIZE is balanced: one of 5 size bins (5-6.5, 6.5-8, 8-10, 10-12, 12-14.5 px) is chosen with equal chance, a target size is
     drawn inside it, and a bank drone whose size is within a factor 0.75 to 1.33 of the target is scaled to that size (so tiny and
     large drones appear as often as the common 7 to 9 px ones, on any background); random contrast 0.9 to 1.3,
     random position (not within 20 px of an existing label, not near the edge, not on black picture border). The IR patch is put at
     the position, the RGB patch at the position plus the drone's own RGB-IR gap. 1 drone per picture, 2 in 20% of them.
  4. Label. A YOLO line (class 5) for the IR box, as for all training labels; the labels of the background frame are copied.
Output: <data>/rgbt-tiny/fusion_cp/<tag>_f<k>/{images,labels}/cp_<i>.png|txt and training lists
<data>/rgbt-tiny/splits/<tag>_f<k>/labels_v1/fusion/{train,val,test}.txt, fusion.yaml, split_info.yaml; train.txt is the original train
list plus the synthetic pictures, val and test are copied unchanged. splits/<tag>_f<k>/assignment.csv is a copy of the source fold.
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
H = 12                      # half size of a patch, px
CTX = 8                     # extra context for the background estimate, px
SIZE_MIN, SIZE_MAX = 5.0, 14.0


def lum(a):
    return a if a.ndim == 2 else a.astype(np.float32).mean(axis=2)


def make_patch(img, box, ch):
    """(deviation, alpha, centre, peak) of the drone in `box` (x1, y1, x2, y2) for the channels `ch` of the 4-channel picture, 2H x 2H px, or None."""
    cx, cy = int(round((box[0] + box[2]) / 2)), int(round((box[1] + box[3]) / 2))
    r = H + CTX
    if cx - r < 0 or cy - r < 0 or cx + r > img.shape[1] or cy + r > img.shape[0]:
        return None
    reg = img[cy - r:cy + r, cx - r:cx + r, ch].astype(np.float32)
    reg2 = reg if reg.ndim == 3 else reg[:, :, None]
    bg = np.dstack([cv2.medianBlur(np.clip(reg2[:, :, c], 0, 255).astype(np.uint8), 13).astype(np.float32) for c in range(reg2.shape[2])])
    dev = reg2 - bg
    if dev.shape[2] == 3:                       # RGB: brightness deviation only, same for the three channels
        dev = np.repeat(dev.mean(axis=2, keepdims=True), 3, axis=2)
    d = np.abs(dev).mean(axis=2)
    yy, xx = np.mgrid[0:2 * r, 0:2 * r]
    bx1, by1, bx2, by2 = box[0] - (cx - r), box[1] - (cy - r), box[2] - (cx - r), box[3] - (cy - r)
    inside = ((xx >= bx1 - 3) & (xx <= bx2 + 3) & (yy >= by1 - 3) & (yy <= by2 + 3)).astype(np.float32)
    ring = (inside == 0)
    sig = 1.4826 * np.median(d[ring]) + 0.5
    a = np.clip((d - 2 * sig) / (3 * sig), 0, 1) * cv2.GaussianBlur(inside, (0, 0), 1.0)
    a = cv2.GaussianBlur(a, (0, 0), 0.7)
    if a.max() < 0.3:
        return None
    sl = slice(CTX, CTX + 2 * H)
    peak = float((np.abs(dev).mean(axis=2) * inside).max())
    return dev[sl, sl], a[sl, sl], (cx, cy), peak


def paste(out, dev, alpha, cx, cy, gain):
    """add gain * dev * alpha to `out` (h, w, c) at centre (cx, cy); False if it does not fit."""
    h, w = alpha.shape
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    if x0 < 0 or y0 < 0 or x0 + w > out.shape[1] or y0 + h > out.shape[0]:
        return False
    sub = out[y0:y0 + h, x0:x0 + w].astype(np.float32)
    sub = sub + gain * dev * alpha[:, :, None]
    out[y0:y0 + h, x0:x0 + w] = np.clip(sub, 0, 255).astype(np.uint8)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--source", default="cv1", help="source tag (splits <tag>_f<k>)")
    ap.add_argument("--tag", default="cv1cp", help="new tag")
    ap.add_argument("--n", type=int, default=5000, help="synthetic pictures")
    ap.add_argument("--per-scene", type=int, default=400, help="at most this many bank drones per scene")
    ap.add_argument("--exclude-scenes", nargs="*", default=["S005", "S022"], help="scenes whose drones stay out of the bank (doubtful labels or too faint)")
    ap.add_argument("--min-dev", type=float, default=25.0, help="smallest peak IR deviation (grey levels) of a drone in the bank")
    ap.add_argument("--gain-lo", type=float, default=0.9)
    ap.add_argument("--gain-hi", type=float, default=1.3)
    ap.add_argument("--twins", action="store_true", help="also add the untouched background of every synthetic picture (no drone) as a negative twin")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", type=int, default=0, help="write a film strip of this many pictures to <out>/preview.png")
    ap.add_argument("--data")
    a = ap.parse_args()
    data = data_dir(a.data)
    rng = np.random.default_rng(a.seed + 1000 * a.fold)
    meta = ROOT / "metadata"
    clips = pd.read_csv(meta / "clips.csv")[["clip", "session"]]
    sess_of = dict(zip(clips["clip"], clips["session"]))
    asg = pd.read_csv(ROOT / "splits" / f"{a.source}_f{a.fold}" / "assignment.csv")
    train = set(asg[(asg["split"] == "train") & (asg["dataset"] == "rgbt")]["clip"])
    images = data / "rgbt-tiny" / "fusion_v1" / "images"
    labels = data / "rgbt-tiny" / "fusion_v1" / "labels"

    # 1. drone bank
    b = pd.read_csv(meta / "boxes_drone.csv")
    b = b[(b["dataset"] == "rgbt") & b["clip"].isin(train)]
    ir = b[b["modality"] == "ir"]
    rg = b[b["modality"] == "rgb"]
    m = ir.merge(rg, on=["clip", "frame", "track_id"], suffixes=("_ir", "_rgb"))
    m = m[(m["size_px_ir"] >= SIZE_MIN) & (m["size_px_ir"] <= SIZE_MAX)]
    m["session"] = m["clip"].map(sess_of)
    bank = {}
    for s, g in m.groupby("session"):
        if s in a.exclude_scenes:
            continue
        g = g.sample(min(len(g), a.per_scene * 2), random_state=a.seed)
        items = []
        for r in g.itertuples():
            img = cv2.imread(str(images / r.clip / f"{int(r.frame):05d}.png"), cv2.IMREAD_UNCHANGED)
            pi = make_patch(img, (r.x1_ir, r.y1_ir, r.x2_ir, r.y2_ir), [3])
            pr = make_patch(img[:, :, :3], (r.x1_rgb, r.y1_rgb, r.x2_rgb, r.y2_rgb), [0, 1, 2])
            if pi is None or pr is None or pi[3] < a.min_dev:
                continue
            items.append(dict(ir=pi, rgb=pr, w=r.x2_ir - r.x1_ir, h=r.y2_ir - r.y1_ir, size=r.size_px_ir,
                              gap=(pr[2][0] - pi[2][0], pr[2][1] - pi[2][1]), peak=pi[3]))
            if len(items) >= a.per_scene:
                break
        if items:
            bank[s] = items
    print(f"fold {a.fold}: drone bank {sum(len(v) for v in bank.values())} visible drones: " + ", ".join(f"{s} {len(v)}" for s, v in sorted(bank.items())), flush=True)

    # 2. backgrounds
    fr = pd.read_csv(meta / "frames.csv")
    fr = fr[fr["clip"].isin(train) & (fr["n_drones_ir"] == 0)].copy()
    fr["session"] = fr["clip"].map(sess_of)
    pools = {s: g[["clip", "frame"]].to_numpy() for s, g in fr.groupby("session")}
    print(f"backgrounds: {sum(len(v) for v in pools.values())} drone-free frames in {len(pools)} scenes", flush=True)

    out_dir = data / "rgbt-tiny" / "fusion_cp" / f"{a.tag}_f{a.fold}"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    made, strip = [], []
    flat = [(s, it) for s in sorted(bank) for it in bank[s]]
    fsize = np.array([it["size"] for _, it in flat])
    BINS = [(5.0, 6.5), (6.5, 8.0), (8.0, 10.0), (10.0, 12.0), (12.0, 14.5)]
    pool_scenes = sorted(pools)
    sizes_made = []
    tries = 0
    ncp = 0
    while ncp < a.n and tries < a.n * 5:
        tries += 1
        bs = pool_scenes[rng.integers(len(pool_scenes))]
        clip, f = pools[bs][rng.integers(len(pools[bs]))]
        lab_f = labels / clip / f"{int(f):05d}.txt"
        lines = lab_f.read_text().splitlines() if lab_f.exists() else []
        if any(l.split()[0] == "5" for l in lines):
            continue
        img = cv2.imread(str(images / clip / f"{int(f):05d}.png"), cv2.IMREAD_UNCHANGED)
        out = img.copy()
        existing = [(float(l.split()[1]) * 640, float(l.split()[2]) * 512) for l in lines]
        n_drones = 2 if rng.random() < 0.2 else 1
        new_lines, info = [], []
        for _ in range(n_drones):
            lo, hi = BINS[rng.integers(len(BINS))]
            target = float(rng.uniform(lo, hi))
            cand = np.nonzero((fsize >= target / 1.33) & (fsize <= target / 0.75))[0]
            if len(cand) == 0:
                continue
            ss, it = flat[int(cand[rng.integers(len(cand))])]
            s = target / it["size"]
            gain = float(rng.uniform(a.gain_lo, a.gain_hi))
            ok = False
            for _try in range(30):
                px, py = float(rng.uniform(40, 600)), float(rng.uniform(40, 472))
                if any(abs(px - ex) < 20 and abs(py - ey) < 20 for ex, ey in existing):
                    continue
                if (img[int(py) - 12:int(py) + 12, int(px) - 12:int(px) + 12, :] > 0).mean() < 0.95:   # black picture border
                    continue
                ok = True
                break
            if not ok:
                continue
            def scaled(p):
                d = cv2.resize(p[0], None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
                al = cv2.resize(p[1], None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
                return d if d.ndim == 3 else d[:, :, None], al
            di, ai = scaled(it["ir"])
            dr, ar = scaled(it["rgb"])
            if not (paste(out[:, :, 3:4], di, ai, px, py, gain) and paste(out[:, :, :3], dr, ar, px + it["gap"][0], py + it["gap"][1], gain)):
                continue
            bw, bh = it["w"] * s, it["h"] * s
            new_lines.append(f"5 {px / 640:.6f} {py / 512:.6f} {bw / 640:.6f} {bh / 512:.6f}")
            existing.append((px, py))
            info.append((ss, bs, s, gain, it["gap"], px, py, it["size"] * s))
            sizes_made.append(it["size"] * s)
        if not new_lines:
            continue
        i = ncp
        ncp += 1
        cv2.imwrite(str(out_dir / "images" / f"cp_{i:05d}.png"), out)
        (out_dir / "labels" / f"cp_{i:05d}.txt").write_text("\n".join(lines + new_lines) + "\n")
        made.append(f"cp_{i:05d}")
        if a.twins and not a.preview:
            cv2.imwrite(str(out_dir / "images" / f"tw_{i:05d}.png"), img)
            (out_dir / "labels" / f"tw_{i:05d}.txt").write_text(("\n".join(lines) + "\n") if lines else "")
            made.append(f"tw_{i:05d}")
        if a.preview and len(strip) < a.preview:
            strip.append((out, img, info[0]))
    print(f"made {len(made)} pictures in {out_dir}", flush=True)
    h_, _ = np.histogram(sizes_made, bins=[5, 6.5, 8, 10, 12, 14.5])
    print("pasted drone sizes (5-6.5, 6.5-8, 8-10, 10-12, 12-14.5 px):", h_.tolist(), "bank sizes:", np.histogram(fsize, bins=[5, 6.5, 8, 10, 12, 14.5])[0].tolist(), flush=True)

    if a.preview:
        tiles = []
        for out, orig, (ss, bs, s, gain, gap, px, py, size) in strip:
            x0 = int(min(max(px - 24, 0), 640 - 48)); y0 = int(min(max(py - 24, 0), 512 - 48))
            col = []
            for pic, nm in ((orig, "original"), (out, "with drone")):
                rgb = cv2.resize(pic[y0:y0 + 48, x0:x0 + 48, [2, 1, 0]], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
                irg = cv2.cvtColor(cv2.resize(pic[y0:y0 + 48, x0:x0 + 48, 3], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
                for t in (rgb, irg):
                    if nm == "with drone":
                        cv2.rectangle(t, (int((px - size / 2 - x0) * 4), int((py - size / 2 - y0) * 4)), (int((px + size / 2 - x0) * 4), int((py + size / 2 - y0) * 4)), (0, 200, 0), 1)
                col += [rgb, irg]
            cap = np.full((34, col[0].shape[1], 3), 255, np.uint8)
            cv2.putText(cap, f"drone from {ss}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1)
            cv2.putText(cap, f"on {bs}, {size:.1f}px", (3, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1)
            tiles.append(np.vstack([cap] + col))
        cv2.imwrite(str(out_dir / "preview.png"), np.hstack([np.hstack([t, np.full((t.shape[0], 4, 3), 255, np.uint8)]) for t in tiles]))
        print("preview:", out_dir / "preview.png")
        return

    # 3. lists
    base = data / "rgbt-tiny" / "splits"
    src = base / f"{a.source}_f{a.fold}" / "labels_v1" / "fusion"
    dst = base / f"{a.tag}_f{a.fold}" / "labels_v1" / "fusion"
    dst.mkdir(parents=True, exist_ok=True)
    orig = (src / "train.txt").read_text().split()
    syn = [f"./../../../../fusion_cp/{a.tag}_f{a.fold}/images/{n}.png" for n in made]
    (dst / "train.txt").write_text("\n".join(orig + syn) + "\n")
    for f in ("val.txt", "test.txt"):
        shutil.copy(src / f, dst / f)
    for f in ("fusion.yaml", "split_info.yaml"):
        (dst / f).write_text((src / f).read_text().replace(f"{a.source}_f{a.fold}", f"{a.tag}_f{a.fold}"))
    rep = ROOT / "splits" / f"{a.tag}_f{a.fold}"
    rep.mkdir(exist_ok=True)
    shutil.copy(ROOT / "splits" / f"{a.source}_f{a.fold}" / "assignment.csv", rep / "assignment.csv")
    (rep / "config.yaml").write_text(f"version: {a.tag}_f{a.fold}\nsource: {a.source}_f{a.fold}\ncopy-paste: {len(made)} synthetic pictures added to train "
                                     f"(tools/make_copypaste.py, drones from the fold's train drone scenes only); val and test unchanged\n")
    print(f"lists: train {len(orig)} + {len(syn)} synthetic -> {dst}")


if __name__ == "__main__":
    main()
