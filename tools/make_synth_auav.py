"""Synthetic set: real Anti-UAV drones (16 to 50 px) pasted on drone-free RGBT-Tiny backgrounds, soft edges, matched IR level.

    python tools/make_synth_auav.py --n 40 --preview 8 --tag synth1     # look at a few pictures first
    python tools/make_synth_auav.py --n 1500 --tag synth1               # the real run

Why: RGBT-Tiny gives many different scenes but only 5 to 12 px drones; Anti-UAV gives many different drones at 16 to 80 px
but few scenes. This puts the Anti-UAV drones on the RGBT-Tiny scenes.

Anti-UAV recordings are split first (every third recording is HELD OUT, never pasted), so the held-out ones stay a real test.

Per drone (source = a kept Anti-UAV frame from fusion_v5, IR box = label):
  1. Background model: a plane (a + bx + cy) fitted to the ring of pixels outside the grown box, per channel. dev = pixel - plane.
     sigma_s = noise of the ring.
  2. Alpha: pixels inside the grown box whose |dev| is above 2.5 sigma, closed, holes filled, then blurred with a Gaussian whose
     width grows with the drone size (soft edge, not a cut-out).
  3. Paste at a new scale (target size drawn log-uniform 16 to 50 px): scaled dev * alpha is ADDED to the new background, so a hot IR
     drone stays hot and a dark one dark. The deviation is multiplied by sigma_t / sigma_s (high-pass noise of the target and source background, per modality) so the
     drone has the same contrast to noise as in the source (IR level matched to the new scene), then by a random 0.8 to 1.25.
     The patch is blurred a little (random 0 to 0.7 px). The source RGB-IR offset of the drone is measured and removed, then
     the RGB patch is shifted by a gap drawn from the REAL RGBT-Tiny gaps (11k pairs: median 2.9 px, mean (-2.2, -1.3) px).
  4. Light matching: a drone from a night picture goes only on a night background, a drone from a day picture (body visible in RGB)
     only on a day background. So "day background, drone not visible in RGB" does not occur.
  5. Label: YOLO line, class 5, the IR box.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 512
NIGHT = 25.0                # mean RGB below this = night (the drone is not visible in RGB)


def plane_fit(win, mask):
    """plane over the pixels where mask is True, per channel -> (background array like win, sigma). win: (h, w, c) float32."""
    h, w, c = win.shape
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.stack([np.ones(mask.sum()), xx[mask], yy[mask]], 1).astype(np.float32)
    full = np.stack([np.ones(h * w), xx.ravel(), yy.ravel()], 1).astype(np.float32)
    bg = np.empty_like(win)
    res = []
    for k in range(c):
        coef = np.linalg.lstsq(A, win[:, :, k][mask], rcond=None)[0]
        bg[:, :, k] = (full @ coef).reshape(h, w)
        res.append((win[:, :, k][mask] - A @ coef))
    sig = 1.4826 * np.median(np.abs(np.concatenate(res))) + 0.5
    return bg, float(sig)


def hp_sigma(chan, mask=None):
    """noise: MAD of (picture - Gaussian blur), over `mask` if given. Same estimator for the source ring and the target window."""
    hp = chan - cv2.GaussianBlur(chan, (0, 0), 2.0)
    v = hp[mask] if mask is not None else hp.ravel()
    return float(1.4826 * np.median(np.abs(v)) + 0.5)


def make_patch(img, box):
    """dict(dev (h, w, 4), alpha (h, w), size, w, h, sigma) from a 4-channel frame (B, G, R, IR) and IR box, or None."""
    x1, y1, x2, y2 = box
    size = max(x2 - x1, y2 - y1)
    if size < 12:
        return None
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    r = int(round(size * 1.1 + 8))
    ix, iy = int(round(cx)), int(round(cy))
    if ix - r < 0 or iy - r < 0 or ix + r > W or iy + r > H:
        return None
    win = img[iy - r:iy + r, ix - r:ix + r].astype(np.float32)
    if (win[:, :, 3] == 0).mean() > 0.02:
        return None
    yy, xx = np.mgrid[0:2 * r, 0:2 * r]
    bx1, by1, bx2, by2 = x1 - (ix - r), y1 - (iy - r), x2 - (ix - r), y2 - (iy - r)
    g = 0.2 * size + 3
    inside = (xx >= bx1 - g) & (xx <= bx2 + g) & (yy >= by1 - g) & (yy <= by2 + g)
    bg, sig = plane_fit(win, ~inside)
    dev = win - bg
    lum = win[:, :, :3].mean(axis=2)
    sig_ir, sig_rgb = hp_sigma(win[:, :, 3], ~inside), hp_sigma(lum, ~inside)
    dev[:, :, :3] = (dev[:, :, :3].mean(axis=2, keepdims=True))      # RGB: brightness only, same for B, G, R (no coloured blobs)
    strength = np.abs(dev[:, :, 3])
    box_in = (xx >= bx1 - 2) & (xx <= bx2 + 2) & (yy >= by1 - 2) & (yy <= by2 + 2)
    core = ((strength > 2.5 * sig) & box_in).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    best = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(best) < 0.15 * (x2 - x1) * (y2 - y1):
        return None
    core = np.zeros_like(core)
    cv2.drawContours(core, [best], -1, 1, thickness=-1)
    alpha = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 0.6 + 0.04 * size)
    peak = float((strength * (core > 0)).max())
    if peak < 4 * sig:
        return None
    peak_rgb = float((np.abs(dev[:, :, 0]) * (core > 0)).max())
    wi = np.abs(dev[:, :, 3]) * (core > 0)
    wr = np.abs(dev[:, :, 0]) * (core > 0)
    cxi, cyi = (wi * xx).sum() / wi.sum(), (wi * yy).sum() / wi.sum()
    cxr, cyr = (wr * xx).sum() / max(wr.sum(), 1e-6), (wr * yy).sum() / max(wr.sum(), 1e-6)
    off = (float(cxr - cxi), float(cyr - cyi))                     # source RGB-IR misregistration of the drone body, px
    if np.hypot(*off) > 8:
        return None                                                  # RGB and IR disagree too much to trust
    for c in range(3):
        dev[:, :, c] = cv2.warpAffine(dev[:, :, c], np.float32([[1, 0, -off[0]], [0, 1, -off[1]]]), (dev.shape[1], dev.shape[0]), flags=cv2.INTER_LINEAR)
    rgb_vis = float(np.abs(dev[:, :, 0])[core > 0].mean() / sig_rgb)       # drone body visible in RGB? (mean over the drone, in noise units)
    mean_rgb = rgb_vis * sig_rgb
    lights = peak_rgb / max(mean_rgb, 1e-6) > 6                            # a few bright dots (lights), no body
    night_src = float(win[:, :, :3].mean()) < NIGHT
    return dict(night=night_src, off=off, rgb_ok=(rgb_vis >= 3.0 and not lights), rgb_vis=rgb_vis, dev=dev, alpha=alpha, size=size, w=x2 - x1, h=y2 - y1, s_ir=sig_ir, s_rgb=sig_rgb, peak=peak, peak_rgb=peak_rgb)


def paste(out, dev, alpha, cx, cy, gain):
    h, w = alpha.shape
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    if x0 < 0 or y0 < 0 or x0 + w > out.shape[1] or y0 + h > out.shape[0]:
        return False
    sub = out[y0:y0 + h, x0:x0 + w].astype(np.float32) + gain * dev * alpha[:, :, None]
    out[y0:y0 + h, x0:x0 + w] = np.clip(sub, 0, 255).astype(np.uint8)
    return True


def local_sigma(img, px, py, r=40):
    x0, y0 = int(max(px - r, 0)), int(max(py - r, 0))
    win = img[y0:int(py + r), x0:int(px + r)].astype(np.float32)
    # noise on the IR channel: the MAD of the high-pass (picture minus a blur), robust against edges
    return hp_sigma(win[:, :, 3]), hp_sigma(win[:, :, :3].mean(axis=2))


def smooth_mask(img, half, max_ir, max_rgb):
    """True where a (2 half)^2 window around the pixel is smooth in IR and in RGB brightness (window std below the limits),
    and at least 25 px from the picture edge. Drones fly over sky, water, open ground, not into trees or buildings."""
    k = (2 * half + 1, 2 * half + 1)
    out = np.ones(img.shape[:2], bool)
    for chan, lim in ((img[:, :, 3].astype(np.float32), max_ir), (img[:, :, :3].astype(np.float32).mean(axis=2), max_rgb)):
        m1 = cv2.blur(chan, k)
        m2 = cv2.blur(chan * chan, k)
        out &= np.sqrt(np.maximum(m2 - m1 * m1, 0)) < lim
    out[:half + 5] = False; out[-half - 5:] = False; out[:, :half + 5] = False; out[:, -half - 5:] = False
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2500, help="synthetic pictures; 2500 = 30%% of the drone pictures in train (5829 real + 2500)")
    ap.add_argument("--source", default="v4", help="split whose train list the synthetic pictures are added to (val and test unchanged)")
    ap.add_argument("--tag", default="synth1")
    ap.add_argument("--size-lo", type=float, default=16.0)
    ap.add_argument("--size-hi", type=float, default=50.0)
    ap.add_argument("--per-video", type=int, default=40, help="bank frames per Anti-UAV video")
    ap.add_argument("--max-std-ir", type=float, default=7.0, help="paste only where the IR window std is below this (grey levels)")
    ap.add_argument("--max-std-rgb", type=float, default=12.0, help="same, RGB brightness")
    ap.add_argument("--min-rgb-mean", type=float, default=25.0, help="no RGB drone on a background darker than this (night)")
    ap.add_argument("--min-rgb-vis", type=float, default=3.0, help="no RGB drone if the source drone body is below this many noise units in RGB")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", type=int, default=0)
    ap.add_argument("--data")
    a = ap.parse_args()
    data = data_dir(a.data)
    rng = np.random.default_rng(a.seed)
    au = data / "anti-uav"

    # recordings: every third one is held out
    vids = pd.read_csv(au / "videos.csv")
    vids = vids[vids["kept"] == 1]
    recs = sorted(vids["recording"].unique())
    hold = set(recs[2::3])
    bank_vids = vids[~vids["recording"].isin(hold)]["video"].tolist()
    print(f"recordings {len(recs)}, held out {len(hold)}: {sorted(hold)}; bank videos {len(bank_vids)}", flush=True)

    bx = pd.read_csv(ROOT / "metadata" / "boxes_drone.csv")
    bx = bx[bx["dataset"] == "rgbt"]
    mm = bx[bx["modality"] == "ir"].merge(bx[bx["modality"] == "rgb"], on=["clip", "frame", "track_id"], suffixes=("_i", "_r"))
    gaps = np.stack([(mm.x1_r + mm.x2_r - mm.x1_i - mm.x2_i) / 2, (mm.y1_r + mm.y2_r - mm.y1_i - mm.y2_i) / 2], 1)
    gaps = gaps[np.hypot(gaps[:, 0], gaps[:, 1]) < 20]
    print(f"real RGB-IR gap (RGBT-Tiny, {len(gaps)} pairs): median {np.median(np.hypot(*gaps.T)):.1f} px, mean ({gaps[:, 0].mean():.1f}, {gaps[:, 1].mean():.1f})", flush=True)

    # 1. bank
    fr = pd.read_csv(au / "frames.csv", dtype={"frame": str})
    fr_all = fr
    fr = fr[fr["video"].isin(bank_vids) & (fr["drone_in_label"] == 1) & (fr["rgb_visible"] == 1) & (fr["flag"] == 0)]
    bank = []
    for v, g in fr.groupby("video"):
        g = g.sample(min(len(g), a.per_video * 2), random_state=a.seed)
        n0 = len(bank)
        for r in g.itertuples():
            img = cv2.imread(str(au / "fusion_v5" / "images" / v / f"{r.frame}.png"), cv2.IMREAD_UNCHANGED)
            lab = (au / "fusion_v5" / "labels" / v / f"{r.frame}.txt").read_text().split()
            if img is None or len(lab) < 5:
                continue
            xc, yc, bw, bh = (float(t) for t in lab[1:5])
            box = ((xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H)
            p = make_patch(img, box)
            if p is not None:
                p["video"] = v
                bank.append(p)
            if len(bank) - n0 >= a.per_video:
                break
    sizes = np.array([p["size"] for p in bank])
    offs = np.array([p["off"] for p in bank])
    print(f"source RGB-IR offset of the bank drones (removed): median {np.median(np.hypot(*offs.T)):.1f} px, 90 pct {np.percentile(np.hypot(*offs.T), 90):.1f} px", flush=True)
    print(f"bank: {len(bank)} drones from {len({p['video'] for p in bank})} videos, size px 10/50/90 pct: {np.percentile(sizes, [10, 50, 90]).round(1).tolist()}", flush=True)

    # 2. backgrounds: drone-free RGBT-Tiny train frames (v5 train rgbt), scenes uniform
    asg = pd.read_csv(ROOT / "splits" / "v5" / "assignment.csv")
    train = set(asg[(asg["split"] == "train") & (asg["dataset"] == "rgbt")]["clip"])
    meta = ROOT / "metadata"
    clips = pd.read_csv(meta / "clips.csv")[["clip", "session"]]
    sess_of = dict(zip(clips["clip"], clips["session"]))
    fm = pd.read_csv(meta / "frames.csv")
    fm = fm[fm["clip"].isin(train) & (fm["n_drones_ir"] == 0)].copy()
    fm["session"] = fm["clip"].map(sess_of)
    pools = {s: g[["clip", "frame"]].to_numpy() for s, g in fm.groupby("session")}
    scenes = sorted(pools)
    print(f"backgrounds: {sum(len(v) for v in pools.values())} drone-free frames in {len(scenes)} scenes", flush=True)
    images = data / "rgbt-tiny" / "fusion_v1" / "images"
    labels = data / "rgbt-tiny" / "fusion_v1" / "labels"

    out_dir = data / "rgbt-tiny" / "fusion_cp" / a.tag
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    made, strip, sizes_made = [], [], []
    tries = 0
    n_rgb_off = 0
    while len(made) < a.n and tries < a.n * 6:
        tries += 1
        bs = scenes[rng.integers(len(scenes))]
        clip, f = pools[bs][rng.integers(len(pools[bs]))]
        img = cv2.imread(str(images / clip / f"{int(f):05d}.png"), cv2.IMREAD_UNCHANGED)
        lf = labels / clip / f"{int(f):05d}.txt"
        lines = lf.read_text().splitlines() if lf.exists() else []
        existing = [(float(l.split()[1]) * W, float(l.split()[2]) * H) for l in lines]
        target = float(np.exp(rng.uniform(np.log(a.size_lo), np.log(a.size_hi))))
        night_bg = float(img[:, :, :3].mean()) < a.min_rgb_mean
        ok_light = np.array([(p_["night"] == night_bg) and (night_bg or p_["rgb_ok"]) for p_ in bank])   # night drone on night, day drone (visible in RGB) on day
        cand = np.nonzero((sizes >= target / 1.6) & (sizes <= target / 0.6) & ok_light)[0]
        if len(cand) == 0:
            continue
        p = bank[int(cand[rng.integers(len(cand))])]
        s = target / p["size"]
        half = int(p["dev"].shape[0] * s / 2) + 4
        sm = smooth_mask(img, half, a.max_std_ir, a.max_std_rgb)
        for ex, ey in existing:
            sm[int(max(ey - 40, 0)):int(ey + 40), int(max(ex - 40, 0)):int(ex + 40)] = False
        sm &= cv2.erode((img[:, :, 3] > 0).astype(np.uint8), np.ones((2 * half + 1, 2 * half + 1), np.uint8)).astype(bool)
        ys, xs = np.nonzero(sm)
        if len(ys) < 50:
            continue                                      # no smooth place in this picture
        j = int(rng.integers(len(ys)))
        px, py = float(xs[j]), float(ys[j])
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        dev = cv2.resize(p["dev"], None, fx=s, fy=s, interpolation=interp)
        al = cv2.resize(p["alpha"], None, fx=s, fy=s, interpolation=interp)
        blur = float(rng.uniform(0, 0.7))
        if blur > 0.1:
            dev = cv2.GaussianBlur(dev, (0, 0), blur)
        t_ir, t_rgb = local_sigma(img, px, py)
        jit = float(rng.uniform(0.8, 1.25))
        r_ir = min(float(np.clip(t_ir / p["s_ir"], 0.3, 4.0)) * jit, 110.0 / p["peak"])          # never above 110 grey levels
        r_rgb = min(float(np.clip(t_rgb / p["s_rgb"], 0.3, 4.0)) * jit, 110.0 / max(p["peak_rgb"], 1.0))
        ratio = r_ir
        bg_ir = float(img[int(py) - 10:int(py) + 10, int(px) - 10:int(px) + 10, 3].mean())
        if 250 - bg_ir < 4 * t_ir:
            continue                                       # background already near white in IR: no room for a hot drone
        out = img.copy()
        gap = gaps[rng.integers(len(gaps))]                # a real RGB-IR gap of RGBT-Tiny (source misregistration was removed in make_patch)
        night = float(img[int(py) - 10:int(py) + 10, int(px) - 10:int(px) + 10, :3].mean()) < a.min_rgb_mean
        rgb_on = p["rgb_ok"] and p["rgb_vis"] >= a.min_rgb_vis and not night
        ok = paste(out[:, :, 3:4], dev[:, :, 3:4], al, px, py, r_ir) and (not rgb_on or paste(out[:, :, :3], dev[:, :, :3], al, px + gap[0], py + gap[1], r_rgb))
        n_rgb_off += (not rgb_on)
        if not ok:
            continue
        bw, bh = p["w"] * s, p["h"] * s
        i = len(made)
        cv2.imwrite(str(out_dir / "images" / f"sy_{i:05d}.png"), out)
        (out_dir / "labels" / f"sy_{i:05d}.txt").write_text("\n".join(lines + [f"5 {px / W:.6f} {py / H:.6f} {bw / W:.6f} {bh / H:.6f}"]) + "\n")
        made.append(f"sy_{i:05d}")
        sizes_made.append(target)
        if a.preview and len(strip) < a.preview:
            strip.append((out, img, px, py, target, bs, p["video"][:8], ratio))
    print(f"RGB left unchanged (drone not visible in RGB or night): {n_rgb_off} of {len(made)}", flush=True)
    print(f"made {len(made)} pictures in {out_dir}; pasted sizes 10/50/90 pct: {np.percentile(sizes_made, [10, 50, 90]).round(1).tolist()}", flush=True)

    if a.preview:
        tiles = []
        for out, orig, px, py, size, bs, vid, ratio in strip:
            R = 48
            x0 = int(min(max(px - R, 0), W - 2 * R)); y0 = int(min(max(py - R, 0), H - 2 * R))
            col = []
            for pic in (orig, out):
                rgb = cv2.resize(pic[y0:y0 + 2 * R, x0:x0 + 2 * R, :3], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                irg = cv2.cvtColor(cv2.resize(pic[y0:y0 + 2 * R, x0:x0 + 2 * R, 3], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
                col += [rgb, irg]
            cap = np.full((30, col[0].shape[1], 3), 255, np.uint8)
            cv2.putText(cap, f"scene {bs}, drone {vid}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 20), 1)
            cv2.putText(cap, f"{size:.0f}px, contrast x{ratio:.2f}", (3, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 20), 1)
            tiles.append(np.vstack([cap] + col))
        cv2.imwrite(str(out_dir / "preview.png"), np.hstack([np.hstack([t, np.full((t.shape[0], 4, 3), 255, np.uint8)]) for t in tiles]))
        print("preview:", out_dir / "preview.png  (rows: original RGB, original IR, with drone RGB, with drone IR)")


    if a.preview:
        return
    # 3. lists: train = source train + synthetic; val, test copied; plus the held-out real Anti-UAV recordings as an extra list
    base = data / "rgbt-tiny" / "splits"
    src = base / a.source / "labels_v1" / "fusion"
    dst = base / a.tag / "labels_v1" / "fusion"
    dst.mkdir(parents=True, exist_ok=True)
    orig = (src / "train.txt").read_text().split()
    syn = [f"./../../../../fusion_cp/{a.tag}/images/{n}.png" for n in made]
    (dst / "train.txt").write_text("\n".join(orig + syn) + "\n")
    import shutil
    for f in ("val.txt", "test.txt"):
        shutil.copy(src / f, dst / f)
    hv = vids[vids["recording"].isin(hold)]["video"].tolist()
    ho = [f"./../../../../../anti-uav/fusion_v5/images/{v}/{r.frame}.png" for v in hv for r in fr_all[fr_all["video"] == v].itertuples()]
    (dst / "holdout_auav.txt").write_text("\n".join(ho) + "\n")
    for f in ("fusion.yaml", "split_info.yaml"):
        (dst / f).write_text((src / f).read_text().replace(f"/{a.source}/", f"/{a.tag}/"))
    print(f"lists: train {len(orig)} + {len(syn)} synthetic -> {dst}; held-out Anti-UAV list {len(ho)} frames ({len(hv)} videos)")


if __name__ == "__main__":
    main()
