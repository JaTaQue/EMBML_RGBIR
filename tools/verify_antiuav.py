#!/usr/bin/env python3
"""Independent verification of the Anti-UAV conversion (fusion_v5, split v5, sampling variants).

Run:
    python tools/verify_antiuav.py [--data DATA] [--quick] [--repo REPO]
    python tools/verify_antiuav.py --selftest [--data DATA]

DATA defaults to $EMBML_DATA, else /home/markkus-24/ias0360/data. --quick samples 2000 PNGs for
the pixel check and 30 raw files for the sha256 check (everything else is still complete).

Prints one line per check, `PASS <name> ...` or `FAIL <name>: <reason with examples>`, then a
summary line. Exit code 1 if any check FAILs. A check that cannot run (missing input, exception)
is a FAIL, never a skip.

Checks:
 1 png_channels_and_labels      PNGs are 4ch 512x640 uint8; PNG <-> label <-> fusion_all.txt <-> frames.csv 1:1
 2 no_degenerate_boxes          label lines: class 5, 5 numbers, in [0,1], >=1 px, inside image, no duplicates
 3 kept_videos_registration     refit every raw video from the json (scale, tx, ty, residual, plausibility rule)
                                and compare keep/drop and numbers with videos.csv
 4 no_drone_in_black_rgb        drone boxes lie inside the warped-RGB area; 300 sampled boxes have non-zero RGB
 5 split_checks                 check_split.py v5, v5 vs v4 rows, built lists v5 vs v4
 6 sampling_variants            recipes, sha256 links, expanded lists
 7 reproducible                 raw sha256 vs freeze.yaml; re-convert first and last kept video, compare bytes
 8 labels_match_frames_csv      labels vs frames.csv, flags, dropped frames, kept/dropped videos
 9 stated_status                DATASET_CARD.md says `pending human review`, never a bare `approved`

Choices made where the spec was open:
 - recording = first two underscore parts of the video name (20190925_101846_1_1 -> 20190925_101846).
 - Box centre = x+w/2, y+h/2. One scale for both axes: s = sum(dRGB.dIR)/sum(dRGB.dRGB) on centred points.
 - Check 4 allows 0.5 px of slack at the covered-area edge (label rounding). Pixel crop = box rounded outward.
 - Check 6: every line of an expanded list must belong to a recipe frame (so frames outside the recipe are an error).
   Repeats must be plain integers like `3`.
 - Check 7: every raw *.mp4 must be in freeze.yaml raw_sha256 (json files only if some json is listed).
 - Check 8: kept + dropped frames of a kept video must be exactly {i: i % 10 == 0, i < n_frames}, disjoint.
 - The selftest leaves its scratch folders under DATA/anti-uav/work/verify/ (fixture/ is rebuilt each run).
"""

import argparse
import csv
import hashlib
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 512
RGB_W, RGB_H = 1920, 1080
DEFAULT_DATA = "/home/markkus-24/ias0360/data"
WORKERS = 6


def recording(video):
    return "_".join(video.split("_")[:2])


def ex(items, n=4):
    items = list(items)
    s = "; ".join(str(i) for i in items[:n])
    return f"{s} (+{len(items) - n} more)" if len(items) > n else s


class Ctx:
    def __init__(self, repo, data, quick=False):
        self.repo = Path(repo)
        self.data = Path(data)
        self.A = self.data / "anti-uav"
        self.quick = quick
        self._c = {}

    def cached(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def csv(self, path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"missing input {path}")
        return list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))

    @property
    def videos(self):
        return self.cached("videos", lambda: self.csv(self.A / "videos.csv"))

    @property
    def frames(self):
        return self.cached("frames", lambda: self.csv(self.A / "frames.csv"))

    @property
    def dropped(self):
        return self.cached("dropped", lambda: self.csv(self.A / "dropped_frames.csv"))

    @property
    def kept(self):
        return sorted(v["video"] for v in self.videos if v["kept"].strip() == "1")

    def scan(self, kind):
        """{(video, name): path} for every file under fusion_v5/<kind>/<video>/."""
        def go():
            root = self.A / "fusion_v5" / kind
            if not root.is_dir():
                raise FileNotFoundError(f"missing input {root}")
            out = {}
            for vd in sorted(os.scandir(root), key=lambda e: e.name):
                if not vd.is_dir():
                    out[(vd.name, "")] = vd.path
                    continue
                for f in os.scandir(vd.path):
                    out[(vd.name, f.name)] = f.path
            return out
        return self.cached("scan_" + kind, go)

    @property
    def labels(self):
        """{(video, int frame): [stripped non-empty lines]}"""
        def go():
            out = {}
            for (v, n), p in self.scan("labels").items():
                if re.fullmatch(r"\d{5}\.txt", n):
                    with open(p) as f:
                        out[(v, int(n[:-4]))] = [l.strip() for l in f if l.strip()]
            return out
        return self.cached("labels", go)

    def lists_dir(self, version):
        return self.data / "rgbt-tiny" / "splits" / version / "labels_v1" / "fusion"


def yaml_get(path, key):
    """Top-level scalar from a yaml file."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"missing input {path}")
    try:
        import yaml
        d = yaml.safe_load(open(path))
        return d.get(key) if isinstance(d, dict) else None
    except ImportError:
        for line in open(path):
            if line.startswith(key + ":"):
                return line.split(":", 1)[1].split("#")[0].strip().strip("'\"")
    return None


def yaml_map(path, key):
    """One-level mapping under a top-level key (keys may contain slashes)."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"missing input {path}")
    try:
        import yaml
        d = yaml.safe_load(open(path)) or {}
        return d.get(key) or {}
    except ImportError:
        out, inside = {}, False
        for line in open(path):
            if line.startswith(key + ":"):
                inside = True
                continue
            if inside:
                if line.startswith((" ", "\t")) and ":" in line:
                    k, v = line.strip().split(":", 1)
                    out[k.strip().strip("'\"")] = v.split("#")[0].strip().strip("'\"")
                elif line.strip() and not line.startswith("#"):
                    break
        return out


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- check 1

def _png_worker(path):
    try:
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is None:
            return f"{path}: unreadable"
        if im.dtype != np.uint8 or im.ndim != 3 or im.shape != (H, W, 4):
            return f"{path}: dtype {im.dtype} shape {im.shape}"
    except Exception as e:  # noqa
        return f"{path}: {e}"
    return None


def check_png_channels_and_labels(c):
    pngs, labs = c.scan("images"), c.scan("labels")
    errs = []
    odd = [f"{k[0]}/{k[1]}" for k in pngs if not re.fullmatch(r"\d{5}\.png", k[1])]
    odd += [f"{k[0]}/{k[1]}" for k in labs if not re.fullmatch(r"\d{5}\.txt", k[1])]
    if odd:
        errs.append(f"{len(odd)} files with unexpected names: {ex(odd)}")
    pk = {(v, n[:-4]) for v, n in pngs if n.endswith(".png")}
    lk = {(v, n[:-4]) for v, n in labs if n.endswith(".txt")}
    if pk - lk:
        errs.append(f"{len(pk - lk)} PNGs without label: {ex(sorted(pk - lk))}")
    if lk - pk:
        errs.append(f"{len(lk - pk)} labels without PNG: {ex(sorted(lk - pk))}")
    # fusion_all.txt
    fa = c.A / "fusion_all.txt"
    if not fa.is_file():
        raise FileNotFoundError(f"missing input {fa}")
    lines = [l.strip() for l in open(fa) if l.strip()]
    if len(lines) != len(set(lines)):
        errs.append(f"fusion_all.txt has {len(lines) - len(set(lines))} duplicate lines")
    png_paths = {p for (v, n), p in pngs.items() if n.endswith(".png")}
    a = {os.path.normpath(l) for l in lines}
    b = {os.path.normpath(os.path.abspath(p)) for p in png_paths}
    if a != b:
        a = {os.path.realpath(l) for l in lines}
        b = {os.path.realpath(p) for p in png_paths}
    if a != b:
        errs.append(f"fusion_all.txt differs from PNGs on disk: {len(a - b)} listed but missing "
                    f"({ex(sorted(a - b))}), {len(b - a)} on disk but not listed ({ex(sorted(b - a))})")
    # frames.csv
    fkeys = [(r["video"], int(r["frame"])) for r in c.frames]
    if len(fkeys) != len(set(fkeys)):
        errs.append(f"frames.csv has duplicate rows: {ex([k for k, n in Counter(fkeys).items() if n > 1])}")
    fk = set(fkeys)
    pk_int = {(v, int(s)) for v, s in pk if s.isdigit()}
    if fk - pk_int:
        errs.append(f"{len(fk - pk_int)} frames.csv rows without PNG: {ex(sorted(fk - pk_int))}")
    if pk_int - fk:
        errs.append(f"{len(pk_int - fk)} PNGs not in frames.csv: {ex(sorted(pk_int - fk))}")
    # pixels
    todo = sorted(png_paths)
    if c.quick and len(todo) > 2000:
        todo = random.Random(0).sample(todo, 2000)
    with Pool(WORKERS) as pool:
        bad = [r for r in pool.imap_unordered(_png_worker, todo, chunksize=64) if r]
    if bad:
        errs.append(f"{len(bad)} PNGs not 4ch 512x640 uint8: {ex(bad)}")
    if errs:
        return False, " | ".join(errs)
    return True, f"{len(png_paths)} PNGs ({len(todo)} decoded), labels, fusion_all.txt, frames.csv consistent"


# ---------------------------------------------------------------- check 2

def check_no_degenerate_boxes(c):
    labs = c.labels
    if not labs:
        raise RuntimeError("no label files found")
    errs, nlines = [], 0
    for (v, f), lines in labs.items():
        tag = f"{v}/{f:05d}"
        if len(lines) != len(set(lines)):
            errs.append(f"{tag}: duplicate line")
        for ln in lines:
            nlines += 1
            t = ln.split()
            if len(t) != 5:
                errs.append(f"{tag}: {len(t)} fields '{ln}'")
                continue
            if t[0] != "5":
                errs.append(f"{tag}: class {t[0]}")
            vals = [fnum(x) for x in t[1:]]
            if any(x is None for x in vals):
                errs.append(f"{tag}: non-numeric '{ln}'")
                continue
            xc, yc, w, h = vals
            if any(x < 0 or x > 1 for x in vals):
                errs.append(f"{tag}: value outside [0,1] '{ln}'")
            if w <= 0 or h <= 0 or w * W < 1 - 1e-3 or h * H < 1 - 1e-3:
                errs.append(f"{tag}: box smaller than 1 px ({w * W:.3f}x{h * H:.3f}) '{ln}'")
            e = 2e-6
            if xc - w / 2 < -e or xc + w / 2 > 1 + e or yc - h / 2 < -e or yc + h / 2 > 1 + e:
                errs.append(f"{tag}: box outside image '{ln}'")
    if errs:
        return False, f"{len(errs)} problems: {ex(errs)}"
    return True, f"{nlines} boxes in {len(labs)} label files"


# ---------------------------------------------------------------- check 3

def fit_video(irj, rgbj):
    ir_e, ir_g = irj["exist"], irj["gt_rect"]
    rg_e, rg_g = rgbj["exist"], rgbj["gt_rect"]
    n = min(len(ir_e), len(rg_e), len(ir_g), len(rg_g))
    ic, rc = [], []
    for i in range(n):
        if ir_e[i] == 1 and rg_e[i] == 1 and len(ir_g[i]) == 4 and len(rg_g[i]) == 4:
            x, y, w, h = ir_g[i]
            ic.append((x + w / 2, y + h / 2))
            x, y, w, h = rg_g[i]
            rc.append((x + w / 2, y + h / 2))
    if len(ic) < 20:
        return None
    ic, rc = np.array(ic, float), np.array(rc, float)
    mr, mi = rc.mean(0), ic.mean(0)
    d, e = rc - mr, ic - mi
    den = (d * d).sum()
    if den == 0:
        return None
    s = float((d * e).sum() / den)
    t = mi - s * mr
    res = float(np.median(np.linalg.norm(ic - (s * rc + t), axis=1)))
    return {"s": s, "tx": float(t[0]), "ty": float(t[1]), "res": res, "n": len(ic)}


def plausibility(fits):
    ss = np.array([f["s"] for f in fits.values() if f])
    if len(ss) == 0:
        return lambda s: False
    med = float(np.median(ss))
    mad = float(np.median(np.abs(ss - med)))
    thr = max(5 * 1.4826 * mad, 0.02)
    return lambda s: 0.30 <= s <= 0.37 and abs(s - med) <= thr


def raw_videos(c):
    import json
    raw = c.A / "raw"
    out = {}
    for sp in ("train", "val", "test"):
        d = raw / sp
        if not d.is_dir():
            continue
        for v in sorted(os.listdir(d)):
            if (d / v).is_dir():
                out[v] = d / v
    if not out:
        raise FileNotFoundError(f"no raw videos under {raw}")
    return out, json


def check_kept_videos_registration(c):
    vids, json = raw_videos(c)
    fits, missing = {}, []
    for v, d in vids.items():
        try:
            fits[v] = fit_video(json.load(open(d / "infrared.json")), json.load(open(d / "visible.json")))
        except (OSError, ValueError, KeyError) as e:
            fits[v] = None
            missing.append(f"{v}: {e}")
    plaus = plausibility(fits)
    mine = {}
    for v, f in fits.items():
        mine[v] = bool(f and f["res"] <= 5 and plaus(f["s"]))
    rows = {r["video"]: r for r in c.videos}
    errs = []
    if set(rows) - set(vids):
        errs.append(f"videos.csv rows not in raw: {ex(sorted(set(rows) - set(vids)))}")
    if set(vids) - set(rows):
        errs.append(f"raw videos missing from videos.csv: {ex(sorted(set(vids) - set(rows)))}")
    bad_keep, bad_drop, bad_num = [], [], []
    for v, r in rows.items():
        if v not in fits:
            continue
        f = fits[v]
        csv_keep = r["kept"].strip() == "1"
        desc = "no fit" if not f else f"s={f['s']:.4f} res={f['res']:.2f} plausible={plaus(f['s'])}"
        if csv_keep and not mine[v]:
            bad_keep.append(f"{v} ({desc})")
        if mine[v] and not csv_keep:
            bad_drop.append(f"{v} ({desc}, reason '{r.get('reason', '')}')")
        if f:
            for col, val, tol in (("scale", f["s"], 1e-3), ("tx", f["tx"], 0.05),
                                  ("ty", f["ty"], 0.05), ("residual_px", f["res"], 0.05)):
                got = fnum(r.get(col))
                if got is None:
                    if csv_keep:
                        bad_num.append(f"{v} {col} empty")
                elif abs(got - val) > tol:
                    bad_num.append(f"{v} {col} csv {got:.4f} mine {val:.4f}")
        elif csv_keep:
            bad_num.append(f"{v} kept but no fit from raw json")
    if bad_keep:
        errs.append(f"{len(bad_keep)} kept=1 but I would drop: {ex(bad_keep)}")
    if bad_drop:
        errs.append(f"DISAGREE-drop {len(bad_drop)} videos I would keep but videos.csv drops: {ex(bad_drop)}")
    if bad_num:
        errs.append(f"{len(bad_num)} number mismatches: {ex(bad_num)}")
    if errs:
        return False, " | ".join(errs)
    nk = sum(mine.values())
    return True, (f"{len(vids)} videos refit, {nk} kept, {len(vids) - nk} dropped, all agree with videos.csv"
                  + (f" ({len(missing)} unreadable json treated as no fit)" if missing else ""))


# ---------------------------------------------------------------- check 4

def check_no_drone_in_black_rgb(c):
    vrows = {r["video"]: r for r in c.videos}
    errs, cand, n = [], [], 0
    for r in c.frames:
        if r["drone_in_label"].strip() != "1":
            continue
        v, f = r["video"], int(r["frame"])
        vr = vrows.get(v)
        lines = c.labels.get((v, f))
        if vr is None:
            errs.append(f"{v}/{f}: video not in videos.csv")
            continue
        if not lines:
            errs.append(f"{v}/{f}: drone_in_label=1 but no label line")
            continue
        s, tx, ty = fnum(vr["scale"]), fnum(vr["tx"]), fnum(vr["ty"])
        if None in (s, tx, ty):
            errs.append(f"{v}: scale/tx/ty empty")
            continue
        t = lines[0].split()
        xc, yc, w, h = (float(x) for x in t[1:5])
        x0, x1, y0, y1 = (xc - w / 2) * W, (xc + w / 2) * W, (yc - h / 2) * H, (yc + h / 2) * H
        n += 1
        e = 0.5
        if x0 < tx - e or x1 > tx + RGB_W * s + e or y0 < ty - e or y1 > ty + RGB_H * s + e:
            errs.append(f"{v}/{f:05d}: box x[{x0:.1f},{x1:.1f}] y[{y0:.1f},{y1:.1f}] outside RGB area "
                        f"x[{tx:.1f},{tx + RGB_W * s:.1f}] y[{ty:.1f},{ty + RGB_H * s:.1f}]")
        cand.append((v, f, x0, x1, y0, y1))
    if not n and not errs:
        errs.append("no kept frame with a drone label")
    zero = []
    for v, f, x0, x1, y0, y1 in random.Random(0).sample(cand, min(300, len(cand))):
        p = c.A / "fusion_v5" / "images" / v / f"{f:05d}.png"
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] < 3:
            zero.append(f"{v}/{f:05d}: unreadable")
            continue
        crop = im[max(0, int(math.floor(y0))):min(H, int(math.ceil(y1))),
                  max(0, int(math.floor(x0))):min(W, int(math.ceil(x1))), :3]
        if crop.size == 0 or not crop.any():
            zero.append(f"{v}/{f:05d}")
    if zero:
        errs.append(f"{len(zero)} of {min(300, len(cand))} sampled boxes have all-zero RGB pixels: {ex(zero)}")
    if errs:
        return False, f"{len(errs)} problems: {ex(errs)}"
    return True, f"{n} drone boxes inside the RGB area, {min(300, len(cand))} sampled boxes have RGB pixels"


# ---------------------------------------------------------------- check 5

def read_assign(path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"missing input {p}")
    return [(r["dataset"], r["clip"], r["group"], r["split"])
            for r in csv.DictReader(open(p, encoding="utf-8-sig", newline=""))]


def read_list(folder, name):
    p = Path(folder) / name
    if not p.is_file():
        raise FileNotFoundError(f"missing input {p}")
    return [os.path.normpath(os.path.join(folder, l.strip())) for l in open(p) if l.strip()]


def check_split_checks(c):
    errs = []
    tool = c.repo / "tools" / "check_split.py"
    if not tool.is_file():
        raise FileNotFoundError(f"missing input {tool}")
    env = dict(os.environ, EMBML_DATA=str(c.data))
    r = subprocess.run([sys.executable, "tools/check_split.py", "v5"], cwd=c.repo, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        errs.append(f"check_split.py v5 exit {r.returncode}: {ex((r.stdout + r.stderr).strip().splitlines()[-3:], 3)}")
    chk = c.repo / "splits" / "v5" / "checks.txt"
    if not chk.is_file() or not chk.read_text().strip():
        errs.append("splits/v5/checks.txt missing or empty")
    v4 = read_assign(c.repo / "splits" / "v4" / "assignment.csv")
    v5 = read_assign(c.repo / "splits" / "v5" / "assignment.csv")
    if len(v5) != len(set(v5)):
        errs.append("v5 assignment has duplicate rows")
    vt = lambda rows: {r for r in rows if r[3] in ("val", "test")}
    if vt(v5) != vt(v4):
        errs.append(f"v5 val/test rows differ from v4: {ex(sorted(vt(v5) ^ vt(v4)))}")
    kept = c.kept
    expect = set(v4) | {("auav", v, recording(v), "train") for v in kept}
    if set(v5) != expect:
        errs.append(f"v5 rows != v4 rows + one auav train row per kept video (group = date_time): "
                    f"unexpected {ex(sorted(set(v5) - expect))}; missing {ex(sorted(expect - set(v5)))}")
    auav = sorted(r[1] for r in v5 if r[0] == "auav")
    if auav != kept:
        errs.append(f"auav clips != kept videos: extra {ex(sorted(set(auav) - set(kept)))}, "
                    f"missing {ex(sorted(set(kept) - set(auav)))}")
    d4, d5 = c.lists_dir("v4"), c.lists_dir("v5")
    for sp in ("val", "test"):
        a, b = read_list(d4, f"{sp}.txt"), read_list(d5, f"{sp}.txt")
        if a != b:
            errs.append(f"v5 {sp}.txt differs from v4 ({len(b)} vs {len(a)} lines)")
    t4, t5 = read_list(d4, "train.txt"), read_list(d5, "train.txt")
    nf = len(c.frames)
    if len(t5) != len(t4) + nf:
        errs.append(f"v5 train.txt has {len(t5)} lines, expected {len(t4)} + {nf} = {len(t4) + nf}")
    c4, c5 = Counter(t4), Counter(t5)
    if c4 - c5:
        errs.append(f"{sum((c4 - c5).values())} v4 train lines missing in v5: {ex(list((c4 - c5)))}")
    extra = [os.path.realpath(p) for p in (c5 - c4).elements()]
    fa = c.A / "fusion_all.txt"
    if not fa.is_file():
        raise FileNotFoundError(f"missing input {fa}")
    allp = [os.path.realpath(l.strip()) for l in open(fa) if l.strip()]
    if Counter(extra) != Counter(allp):
        se, sa = set(extra), set(allp)
        errs.append(f"extra v5 train lines != kept PNGs: {len(se - sa)} extra not kept ({ex(sorted(se - sa))}), "
                    f"{len(sa - se)} kept not listed ({ex(sorted(sa - se))})")
    if errs:
        return False, " | ".join(errs)
    return True, f"check_split v5 ok, v5 = v4 + {len(kept)} auav videos, val/test identical, train +{nf} lines"


# ---------------------------------------------------------------- check 6

def stem_key(dataset, stem):
    return str(int(stem)) if dataset == "auav" else stem


def check_sampling_variants(c):
    base = c.repo / "splits" / "v5" / "sampling"
    if not base.is_dir():
        raise FileNotFoundError(f"missing input {base}")
    variants = sorted(p.name for p in base.iterdir() if p.is_dir())
    errs = []
    if len(variants) < 2:
        errs.append(f"only {len(variants)} variants ({variants}), need at least 2")
    apath = c.repo / "splits" / "v5" / "assignment.csv"
    if not apath.is_file():
        raise FileNotFoundError(f"missing input {apath}")
    real = sha256_file(apath)
    cfg = yaml_get(c.repo / "splits" / "v5" / "config.yaml", "assignment_sha256")
    if cfg != real:
        errs.append(f"config.yaml assignment_sha256 {cfg} != real {real}")
    assign = read_assign(apath)
    split_of = {r[1]: (r[0], r[3]) for r in assign}
    auav_frames = {(r["video"], str(int(r["frame"]))) for r in c.frames}
    rgbt_frames = set()
    for p in read_list(c.lists_dir("v4"), "train.txt"):
        rgbt_frames.add((os.path.basename(os.path.dirname(p)), os.path.splitext(os.path.basename(p))[0]))
    for var in variants:
        vd = base / var
        tag = f"[{var}]"
        for fn in ("recipe.csv", "recipe.yaml", "README.md"):
            if not (vd / fn).is_file():
                errs.append(f"{tag} missing {fn}")
        if not (vd / "recipe.csv").is_file():
            continue
        ry = yaml_get(vd / "recipe.yaml", "assignment_sha256") if (vd / "recipe.yaml").is_file() else None
        if ry != real:
            errs.append(f"{tag} recipe.yaml assignment_sha256 {ry} != real")
        want = {}
        bad = []
        for r in c.csv(vd / "recipe.csv"):
            ds, clip, fr, rep = r["dataset"], r["clip"], r["frame"].strip(), r["repeats"].strip()
            if not re.fullmatch(r"\d+", rep) or int(rep) < 1:
                bad.append(f"{clip}/{fr} repeats '{rep}'")
                continue
            if clip not in split_of or split_of[clip][0] != ds:
                bad.append(f"{ds}/{clip} not in assignment")
                continue
            if split_of[clip][1] != "train":
                bad.append(f"{ds}/{clip} is {split_of[clip][1]}")
                continue
            try:
                k = (ds, clip, stem_key(ds, fr))
            except ValueError:
                bad.append(f"{clip} frame '{fr}'")
                continue
            ok = (clip, k[2]) in auav_frames if ds == "auav" else (clip, fr) in rgbt_frames
            if not ok:
                bad.append(f"{ds}/{clip}/{fr} frame does not exist in v5 train")
                continue
            if k in want:
                bad.append(f"{ds}/{clip}/{fr} listed twice")
            want[k] = int(rep)
        if bad:
            errs.append(f"{tag} recipe.csv {len(bad)} bad rows: {ex(bad)}")
        if not want and not bad:
            errs.append(f"{tag} recipe.csv empty")
        lst = c.lists_dir("v5") / "sampling" / var
        if not (lst / "train.txt").is_file():
            errs.append(f"{tag} missing expanded {lst / 'train.txt'}")
            continue
        got = Counter()
        nontrain = []
        for p in read_list(lst, "train.txt"):
            clip = os.path.basename(os.path.dirname(p))
            stem = os.path.splitext(os.path.basename(p))[0]
            if clip not in split_of:
                nontrain.append(f"{clip} unknown")
                continue
            ds = split_of[clip][0]
            if split_of[clip][1] != "train":
                nontrain.append(f"{clip} ({split_of[clip][1]})")
                continue
            try:
                got[(ds, clip, stem_key(ds, stem))] += 1
            except ValueError:
                nontrain.append(f"{clip}/{stem}")
        if nontrain:
            errs.append(f"{tag} train.txt has {len(nontrain)} non-train lines: {ex(nontrain)}")
        diff = [f"{k[1]}/{k[2]} has {got.get(k, 0)} lines, repeats {want.get(k, 0)}"
                for k in sorted(set(got) | set(want)) if got.get(k, 0) != want.get(k, 0)]
        if diff:
            errs.append(f"{tag} expanded list != recipe in {len(diff)} frames: {ex(diff)}")
    if errs:
        return False, " | ".join(errs)
    return True, f"{len(variants)} variants ({', '.join(variants)}), sha256 {real[:12]} matches recipe and config"


# ---------------------------------------------------------------- check 7

def _hash_rel(args):
    root, rel = args
    try:
        return rel, sha256_file(os.path.join(root, rel))
    except OSError as e:
        return rel, f"ERR {e}"


def check_reproducible(c):
    fz = c.A / "prep" / "freeze.yaml"
    m = yaml_map(fz, "raw_sha256")
    if not m:
        raise RuntimeError("freeze.yaml has no raw_sha256")
    errs = []
    comp = yaml_get(fz, "reproducibility_compare")
    if not comp:
        errs.append("freeze.yaml has no reproducibility_compare")
    raw = c.A / "raw"
    mp4 = sorted(str(p.relative_to(raw)) for p in raw.glob("*/*/*.mp4"))
    miss = [p for p in mp4 if p not in m]
    if miss:
        errs.append(f"{len(miss)} raw mp4 not in freeze.yaml: {ex(miss)}")
    if any(k.endswith(".json") for k in m):
        mj = [str(p.relative_to(raw)) for p in raw.glob("*/*/*.json") if str(p.relative_to(raw)) not in m]
        if mj:
            errs.append(f"{len(mj)} raw json not in freeze.yaml: {ex(mj)}")
    keys = sorted(m)
    if c.quick and len(keys) > 30:
        keys = random.Random(0).sample(keys, 30)
    with Pool(WORKERS) as pool:
        res = pool.map(_hash_rel, [(str(raw), k) for k in keys], chunksize=1)
    bad = [f"{k} ({'missing/unreadable' if h.startswith('ERR') else 'sha differs'})"
           for k, h in res if h != str(m[k]).lower()]
    if bad:
        errs.append(f"{len(bad)} raw files do not match freeze.yaml: {ex(bad)}")
    kept = c.kept
    if not kept:
        errs.append("no kept videos to re-convert")
    else:
        pick = sorted({kept[0], kept[-1]})
        scratch = c.A / "work" / "verify" / "rerun" / f"run_{os.getpid()}_{int(time.time())}"
        scratch.mkdir(parents=True)
        tool = c.repo / "tools" / "antiuav_convert.py"
        if not tool.is_file():
            raise FileNotFoundError(f"missing input {tool}")
        env = dict(os.environ, EMBML_DATA=str(c.data))
        r = subprocess.run([sys.executable, str(tool), "--videos", *pick, "--out", str(scratch)],
                           cwd=c.repo, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            errs.append(f"antiuav_convert.py exit {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
        else:
            nfiles, diffs, first_png = 0, [], None
            for v in pick:
                for kind in ("images", "labels"):
                    ref, new = c.A / "fusion_v5" / kind / v, scratch / kind / v
                    a = set(os.listdir(ref)) if ref.is_dir() else set()
                    b = set(os.listdir(new)) if new.is_dir() else set()
                    if a != b:
                        diffs.append(f"{kind}/{v}: file sets differ (only in fusion_v5 {ex(sorted(a - b), 2)}, "
                                     f"only in rerun {ex(sorted(b - a), 2)})")
                    for f in sorted(a & b):
                        nfiles += 1
                        if sha256_file(ref / f) != sha256_file(new / f):
                            diffs.append(f"{kind}/{v}/{f}")
                            if f.endswith(".png") and first_png is None:
                                first_png = (ref / f, new / f)
            if diffs:
                msg = f"re-conversion of {pick} differs in {len(diffs)} files: {ex(diffs)}"
                if first_png:
                    x = cv2.imread(str(first_png[0]), cv2.IMREAD_UNCHANGED)
                    y = cv2.imread(str(first_png[1]), cv2.IMREAD_UNCHANGED)
                    if x is None or y is None or x.shape != y.shape:
                        msg += f" | first PNG shapes {None if x is None else x.shape} vs {None if y is None else y.shape}"
                    else:
                        msg += f" | first differing PNG has {int((x != y).any(axis=-1).sum())} differing pixels"
                errs.append(msg)
            elif nfiles == 0:
                errs.append("re-conversion produced no files to compare")
            else:
                shutil.rmtree(scratch)  # own scratch, only after a clean pass
    if errs:
        return False, " | ".join(errs)
    return True, f"{len(keys)} raw sha256 match, re-conversion of {pick} byte-identical ({nfiles} files); compare: {comp}"


# ---------------------------------------------------------------- check 8

def check_labels_match_frames_csv(c):
    errs = []
    bad_drone, bad_size, bad_flag = [], [], []
    for r in c.frames:
        v, f = r["video"], int(r["frame"])
        lines = c.labels.get((v, f))
        if lines is None:
            bad_drone.append(f"{v}/{f}: no label file")
            continue
        d = r["drone_in_label"].strip()
        if d not in ("0", "1"):
            bad_drone.append(f"{v}/{f}: drone_in_label '{d}'")
        elif (len(lines) > 0) != (d == "1"):
            bad_drone.append(f"{v}/{f}: drone_in_label={d} but {len(lines)} label lines")
        if d == "1" and lines:
            t = lines[0].split()
            try:
                sz = math.sqrt(float(t[3]) * W * float(t[4]) * H)
                got = fnum(r["size_px"])
                if got is None or abs(got - sz) > 1:
                    bad_size.append(f"{v}/{f}: size_px {r['size_px']} vs label {sz:.2f}")
            except (ValueError, IndexError):
                bad_size.append(f"{v}/{f}: unparsable label")
        fl, why = r["flag"].strip(), r["flag_reason"].strip()
        if fl not in ("0", "1"):
            bad_flag.append(f"{v}/{f}: flag '{fl}'")
        elif (fl == "1") != bool(why):
            bad_flag.append(f"{v}/{f}: flag={fl} reason='{why}'")
    for name, lst in (("drone_in_label vs label file", bad_drone), ("size_px", bad_size), ("flag/flag_reason", bad_flag)):
        if lst:
            errs.append(f"{len(lst)} {name} problems: {ex(lst)}")
    kept_set = set(c.kept)
    vrows = {r["video"]: r for r in c.videos}
    kf, df = {}, {}
    for r in c.frames:
        kf.setdefault(r["video"], set()).add(int(r["frame"]))
    for r in c.dropped:
        df.setdefault(r["video"], set()).add(int(r["frame"]))
    alien = sorted((set(kf) | set(df)) - kept_set)
    if alien:
        errs.append(f"frames.csv/dropped_frames.csv mention non-kept videos: {ex(alien)}")
    stray = []
    for (v, f) in ((v, f) for v, s in df.items() for f in s):
        for kind, ext in (("images", "png"), ("labels", "txt")):
            if (c.A / "fusion_v5" / kind / v / f"{f:05d}.{ext}").exists():
                stray.append(f"{v}/{f:05d}.{ext}")
    if stray:
        errs.append(f"{len(stray)} dropped frames have an output file: {ex(stray)}")
    part = []
    for v in sorted(kept_set):
        k, d = kf.get(v, set()), df.get(v, set())
        if not k:
            errs.append(f"kept video {v} has no frames in frames.csv")
        if k & d:
            part.append(f"{v}: frames in both kept and dropped {ex(sorted(k & d), 3)}")
        n = fnum(vrows[v].get("n_frames"))
        if n is None:
            part.append(f"{v}: n_frames empty in videos.csv")
        else:
            want = set(range(0, int(n), 10))
            if (k | d) != want:
                part.append(f"{v}: kept+dropped != frames with index%10==0 below {int(n)}, unaccounted "
                            f"{ex(sorted(want - (k | d)), 3)}, unexpected {ex(sorted((k | d) - want), 3)}")
    if part:
        errs.append(f"{len(part)} frame accounting problems: {ex(part)}")
    ghosts = []
    for v, r in vrows.items():
        if r["kept"].strip() == "0":
            if not r["reason"].strip():
                ghosts.append(f"{v}: dropped without reason")
            for kind in ("images", "labels"):
                if (c.A / "fusion_v5" / kind / v).exists():
                    ghosts.append(f"{v}: dropped but {kind} folder exists")
        elif r["kept"].strip() != "1":
            ghosts.append(f"{v}: kept '{r['kept']}'")
    if ghosts:
        errs.append(f"{len(ghosts)} videos.csv problems: {ex(ghosts)}")
    if errs:
        return False, " | ".join(errs)
    return True, f"{len(c.frames)} frames.csv rows, {len(c.dropped)} dropped frames, {len(kept_set)} kept videos consistent"


# ---------------------------------------------------------------- check 9

def check_stated_status(c):
    p = c.A / "DATASET_CARD.md"
    if not p.is_file():
        raise FileNotFoundError(f"missing input {p}")
    t = p.read_text()
    errs = []
    if "pending human review" not in t:
        errs.append("text `pending human review` not found")
    bare = [m.start() for m in re.finditer(r"approved", t, re.I)
            if not re.search(r"not\s+$", t[max(0, m.start() - 6):m.start()], re.I)]
    if bare:
        errs.append(f"`approved` outside `not approved` at {len(bare)} places, e.g. ...{t[max(0, bare[0] - 30):bare[0] + 20]!r}...")
    if errs:
        return False, " | ".join(errs)
    return True, "card says pending human review, no bare `approved`"


CHECKS = [
    ("png_channels_and_labels", check_png_channels_and_labels),
    ("no_degenerate_boxes", check_no_degenerate_boxes),
    ("kept_videos_registration", check_kept_videos_registration),
    ("no_drone_in_black_rgb", check_no_drone_in_black_rgb),
    ("split_checks", check_split_checks),
    ("sampling_variants", check_sampling_variants),
    ("reproducible", check_reproducible),
    ("labels_match_frames_csv", check_labels_match_frames_csv),
    ("stated_status", check_stated_status),
]


def run_checks(ctx, only=None):
    out = []
    for name, fn in CHECKS:
        if only and name not in only:
            continue
        try:
            ok, msg = fn(ctx)
        except Exception as e:  # noqa  cannot run == FAIL
            ok, msg = False, f"cannot run: {type(e).__name__}: {e}"
        out.append((name, ok, msg))
    return out


def fmt(name, ok, msg):
    return f"PASS {name} {msg}" if ok else f"FAIL {name}: {msg}"


# ---------------------------------------------------------------- selftest fixture

STUB = '''import argparse, os, cv2
p = argparse.ArgumentParser()
p.add_argument("--videos", nargs="+"); p.add_argument("--out"); p.add_argument("--data", default=os.environ.get("EMBML_DATA"))
a = p.parse_args()
src = os.path.join(a.data, "anti-uav", "fusion_v5")
flip = os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "FLIP"))
for v in a.videos:
    for kind in ("images", "labels"):
        d = os.path.join(src, kind, v); o = os.path.join(a.out, kind, v); os.makedirs(o, exist_ok=True)
        for f in sorted(os.listdir(d)):
            if flip and f == "00000.png":
                im = cv2.imread(os.path.join(d, f), cv2.IMREAD_UNCHANGED); im[5, 5, 3] ^= 1
                cv2.imwrite(os.path.join(o, f), im)
            else:
                shutil.copy(os.path.join(d, f), os.path.join(o, f)) if False else open(os.path.join(o, f), "wb").write(open(os.path.join(d, f), "rb").read())
'''

FIX_VIDEOS = [
    # name, scale, tx, ty, noise px, kind
    ("20190925_101846_1_1", 0.3333, 10.0, -5.0, 0, "good"),
    ("20190925_101846_1_2", 0.3340, 12.0, -4.0, 0, "good"),
    ("20190926_080000_2_1", 0.3326, 8.0, -6.0, 0, "good"),
    ("20190927_090000_3_1", 0.3333, 10.0, -5.0, 30, "noisy"),
    ("20190928_100000_4_1", 0.45, 10.0, -5.0, 0, "badscale"),
    ("20190929_110000_5_1", 0.3333, 10.0, -5.0, 0, "fewpairs"),
]
NF, NDRONE, NCONV = 300, 250, 280  # frames converted: index % 10 == 0 and < NCONV; the rest of the tenths are dropped


def _write_csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def gen_fixture(root):
    import json
    root = Path(root)
    data, repo = root / "data", root / "repo"
    A = data / "anti-uav"
    rng = np.random.default_rng(1)
    fits, jsons = {}, {}
    raw_hash = {}
    for name, s, tx, ty, noise, kind in FIX_VIDEOS:
        d = A / "raw" / "train" / name
        d.mkdir(parents=True)
        rc = rng.uniform([200, 100], [1700, 1000], size=(NF, 2))
        ic = s * rc + np.array([tx, ty]) + rng.normal(0, noise, size=(NF, 2)) if noise else s * rc + np.array([tx, ty])
        nex = 10 if kind == "fewpairs" else NDRONE
        ir_e = [1 if i < nex else 0 for i in range(NF)]
        rg_e = [1 if i < nex + 2 else 0 for i in range(NF)]
        irj = {"exist": ir_e, "gt_rect": [[float(ic[i, 0] - 10), float(ic[i, 1] - 5), 20.0, 10.0] if ir_e[i] else [] for i in range(NF)]}
        rgj = {"exist": rg_e, "gt_rect": [[float(rc[i, 0] - 30), float(rc[i, 1] - 15), 60.0, 30.0] if rg_e[i] else [] for i in range(NF)]}
        json.dump(irj, open(d / "infrared.json", "w"))
        json.dump(rgj, open(d / "visible.json", "w"))
        for fn in ("infrared.mp4", "visible.mp4"):
            (d / fn).write_bytes(f"dummy {name} {fn}".encode())
            raw_hash[f"train/{name}/{fn}"] = sha256_file(d / fn)
        jsons[name] = (irj, rgj)
        fits[name] = fit_video(irj, rgj)
    plaus = plausibility(fits)
    vrows = []
    for name, s, tx, ty, noise, kind in FIX_VIDEOS:
        f = fits[name]
        keep = bool(f and f["res"] <= 5 and plaus(f["s"]))
        irj, rgj = jsons[name]
        both = sum(1 for a, b in zip(irj["exist"], rgj["exist"]) if a and b)
        vrows.append({"video": name, "official_split": "train", "recording": recording(name), "n_frames": NF,
                      "n_ir": sum(irj["exist"]), "n_rgb": sum(rgj["exist"]), "n_both": both, "kept": int(keep),
                      "reason": "" if keep else {"noisy": "residual > 5 px", "badscale": "scale implausible",
                                                 "fewpairs": "fewer than 20 pairs"}[kind],
                      "scale": f"{f['s']:.6f}" if f else "", "tx": f"{f['tx']:.4f}" if f else "",
                      "ty": f"{f['ty']:.4f}" if f else "", "residual_px": f"{f['res']:.4f}" if f else "",
                      "scale_plausible": int(plaus(f["s"])) if f else 0, "bg_shift_px": 0, "bg_flag": 0})
    vcols = ["video", "official_split", "recording", "n_frames", "n_ir", "n_rgb", "n_both", "kept", "reason", "scale",
             "tx", "ty", "residual_px", "scale_plausible", "bg_shift_px", "bg_flag", "challenge_tags"]
    _write_csv(A / "videos.csv", vrows, vcols)
    # converted output
    frows, drows, allpngs = [], [], []
    for vr in vrows:
        if vr["kept"] != 1:
            continue
        name = vr["video"]
        f = fits[name]
        irj = jsons[name][0]
        s, tx, ty = f["s"], f["tx"], f["ty"]
        (A / "fusion_v5" / "images" / name).mkdir(parents=True)
        (A / "fusion_v5" / "labels" / name).mkdir(parents=True)
        r0, r1 = max(0, int(math.ceil(ty))), min(H, int(RGB_H * s + ty))
        c0, c1 = max(0, int(math.ceil(tx))), min(W, int(RGB_W * s + tx))
        for fr in range(NF):
            if fr % 10:
                continue
            if fr >= NCONV:
                drows.append({"video": name, "frame": fr, "reason": "no_rgb"})
                continue
            img = np.zeros((H, W, 4), np.uint8)
            img[r0:r1, c0:c1, :3] = 80
            img[:, :, 3] = 100
            drone = fr < NDRONE
            label = ""
            if drone:
                x, y, w, h = irj["gt_rect"][fr]
                xa, ya, xb, yb = int(x), int(y), int(math.ceil(x + w)), int(math.ceil(y + h))
                img[ya:yb, xa:xb, 3] = 200
                img[ya:yb, xa:xb, :3] = 120
                label = f"5 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n"
            p = A / "fusion_v5" / "images" / name / f"{fr:05d}.png"
            cv2.imwrite(str(p), img)
            (A / "fusion_v5" / "labels" / name / f"{fr:05d}.txt").write_text(label)
            allpngs.append(str(p))
            fl = (name == FIX_VIDEOS[0][0] and fr == 30)
            frows.append({"video": name, "frame": fr, "residual_px": f"{f['res']:.4f}", "drone_in_label": int(drone),
                          "size_px": f"{math.sqrt(200):.3f}" if drone else "", "in_valid_rgb": 1, "rgb_visible": 1,
                          "flag": int(fl), "flag_reason": "blur" if fl else ""})
    _write_csv(A / "frames.csv", frows, ["video", "frame", "residual_px", "drone_in_label", "size_px", "in_valid_rgb",
                                         "rgb_visible", "flag", "flag_reason"])
    _write_csv(A / "dropped_frames.csv", drows, ["video", "frame", "reason"])
    (A / "fusion_all.txt").write_text("\n".join(sorted(allpngs)) + "\n")
    (A / "DATASET_CARD.md").write_text("# Anti-UAV fusion v5\n\nStatus: pending human review. The data is not approved for training yet.\n")
    (A / "prep").mkdir()
    lines = ["python: 3.12", "opencv: 4.6", "numpy: 1.26", "ffmpeg: 6.0",
             "reproducibility_compare: sha256 of every PNG and label of two videos", "raw_sha256:"]
    lines += [f"  {k}: {v}" for k, v in sorted(raw_hash.items())]
    (A / "prep" / "freeze.yaml").write_text("\n".join(lines) + "\n")
    # repo: tools, splits
    (repo / "tools").mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parent / "check_split.py", repo / "tools" / "check_split.py")
    (repo / "tools" / "antiuav_convert.py").write_text("import shutil\n" + STUB)
    v4rows = [("rgbt", "R1_1", "S000", "train"), ("rgbt", "R1_2", "S000", "train"), ("rgbt", "R2_1", "S001", "val"),
              ("rgbt", "R3_1", "S002", "test"), ("rgbt", "R4_1", "S003", "train")]
    acols = ["dataset", "clip", "group", "split"]
    mk = lambda rows: [dict(zip(acols, r)) for r in rows]
    _write_csv(repo / "splits" / "v4" / "assignment.csv", mk(v4rows), acols)
    (repo / "splits" / "v4" / "checks.txt").write_text("checks: passed\n")
    kept = [vr["video"] for vr in vrows if vr["kept"] == 1]
    v5rows = v4rows + [("auav", v, recording(v), "train") for v in kept]
    _write_csv(repo / "splits" / "v5" / "assignment.csv", mk(v5rows), acols)
    (repo / "splits" / "v5" / "checks.txt").write_text("checks: passed\n")
    sha = sha256_file(repo / "splits" / "v5" / "assignment.csv")
    (repo / "splits" / "v5" / "config.yaml").write_text(f"version: v5\nassignment_sha256: {sha}\n")
    d4 = data / "rgbt-tiny" / "splits" / "v4" / "labels_v1" / "fusion"
    d5 = data / "rgbt-tiny" / "splits" / "v5" / "labels_v1" / "fusion"
    d4.mkdir(parents=True)
    d5.mkdir(parents=True)
    ln = lambda clip, i: f"./../../../../fusion_v1/images/{clip}/{i:05d}.png"
    sp = {"train": [ln(c_, i) for c_ in ("R1_1", "R1_2", "R4_1") for i in range(5)],
          "val": [ln("R2_1", i) for i in range(5)], "test": [ln("R3_1", i) for i in range(5)]}
    for k, v in sp.items():
        (d4 / f"{k}.txt").write_text("\n".join(v) + "\n")
    (d5 / "val.txt").write_text("\n".join(sp["val"]) + "\n")
    (d5 / "test.txt").write_text("\n".join(sp["test"]) + "\n")
    extra = ["./" + os.path.relpath(p, d5) for p in sorted(allpngs)]
    (d5 / "train.txt").write_text("\n".join(sp["train"] + extra) + "\n")
    # sampling
    variants = {
        "upweight_small": [("auav", kept[0], i * 10, 3) for i in range(5)] + [("auav", kept[1], i * 10, 2) for i in range(3)]
                          + [("rgbt", "R1_1", f"{i:05d}", 2) for i in range(2)],
        "uniform_auav": [("auav", kept[2], i * 10, 4) for i in range(10)] + [("rgbt", "R4_1", "00002", 1)],
    }
    for var, rows in variants.items():
        sd = repo / "splits" / "v5" / "sampling" / var
        _write_csv(sd / "recipe.csv", [{"dataset": a, "clip": b, "frame": f"{f:05d}" if isinstance(f, int) else f, "repeats": r}
                                       for a, b, f, r in rows], ["dataset", "clip", "frame", "repeats"])
        (sd / "recipe.yaml").write_text(f"assignment_sha256: {sha}\n")
        (sd / "README.md").write_text(f"{var}\n")
        out = []
        for a, b, f, r in rows:
            fr = f"{f:05d}" if isinstance(f, int) else f
            line = ln(b, int(fr)) if a == "rgbt" else "./" + os.path.relpath(A / "fusion_v5" / "images" / b / f"{fr}.png", d5 / "sampling" / var)
            out += [line] * r
        (d5 / "sampling" / var).mkdir(parents=True)
        (d5 / "sampling" / var / "train.txt").write_text("\n".join(out) + "\n")
    return Ctx(repo, data)


# bad-case mutators: (check, label, fn(ctx))

def _edit_csv(path, fn):
    rows = list(csv.DictReader(open(path, newline="")))
    cols = list(rows[0].keys())
    fn(rows)
    _write_csv(Path(path), rows, cols)


def _sub(path, a, b):
    t = Path(path).read_text()
    assert a in t, (path, a)
    Path(path).write_text(t.replace(a, b, 1))


def _first_png(c, video=None, frame=0):
    v = video or FIX_VIDEOS[0][0]
    return c.A / "fusion_v5" / "images" / v / f"{frame:05d}.png"


def _label(c, video=None, frame=0):
    v = video or FIX_VIDEOS[0][0]
    return c.A / "fusion_v5" / "labels" / v / f"{frame:05d}.txt"


def _set_csv(path, key_col, key, col, val):
    def f(rows):
        n = 0
        for r in rows:
            if r[key_col] == key:
                r[col] = val
                n += 1
        assert n
    _edit_csv(path, f)


def _rewrite_png(p, fn):
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    cv2.imwrite(str(p), fn(im))


def bad_cases():
    V1, V2, V4 = FIX_VIDEOS[0][0], FIX_VIDEOS[1][0], FIX_VIDEOS[3][0]
    sp5 = lambda c: c.repo / "splits" / "v5"
    cases = [
        ("png_channels_and_labels", "label file deleted", lambda c: _label(c).unlink()),
        ("png_channels_and_labels", "3-channel PNG", lambda c: _rewrite_png(_first_png(c), lambda im: im[:, :, :3])),
        ("png_channels_and_labels", "fusion_all.txt line removed",
         lambda c: (c.A / "fusion_all.txt").write_text("".join(open(c.A / "fusion_all.txt").readlines()[1:]))),
        ("no_degenerate_boxes", "class 4", lambda c: _label(c).write_text(_label(c).read_text().replace("5 ", "4 ", 1))),
        ("no_degenerate_boxes", "box outside image", lambda c: _label(c).write_text("5 0.999 0.5 0.1 0.1\n")),
        ("no_degenerate_boxes", "duplicate line", lambda c: _label(c).write_text(_label(c).read_text() * 2)),
        ("no_degenerate_boxes", "width zero", lambda c: _label(c).write_text("5 0.5 0.5 0 0.02\n")),
        ("kept_videos_registration", "residual-bad video marked kept",
         lambda c: _set_csv(c.A / "videos.csv", "video", V4, "kept", "1")),
        ("kept_videos_registration", "good video marked dropped (DISAGREE-drop)",
         lambda c: _set_csv(c.A / "videos.csv", "video", V1, "kept", "0")),
        ("kept_videos_registration", "scale off by 0.01",
         lambda c: _set_csv(c.A / "videos.csv", "video", V1, "scale", "0.343300")),
        ("no_drone_in_black_rgb", "box left of warped RGB (label + same frame)",
         lambda c: _label(c).write_text("5 0.005 0.3 0.03 0.02\n")),
        ("no_drone_in_black_rgb", "RGB pixels black inside box",
         lambda c: _rewrite_png(_first_png(c), lambda im: np.concatenate([np.zeros_like(im[:, :, :3]), im[:, :, 3:]], axis=2))),
        ("split_checks", "val clip moved to train in v5",
         lambda c: _edit_csv(sp5(c) / "assignment.csv", lambda rows: [r.update(split="train") for r in rows if r["clip"] == "R2_1"])),
        ("split_checks", "auav row removed",
         lambda c: _edit_csv(sp5(c) / "assignment.csv", lambda rows: rows.pop())),
        ("split_checks", "v5 train.txt line dropped",
         lambda c: (c.lists_dir("v5") / "train.txt").write_text("".join(open(c.lists_dir("v5") / "train.txt").readlines()[:-1]))),
        ("split_checks", "auav group is whole name, not date_time",
         lambda c: _edit_csv(sp5(c) / "assignment.csv", lambda rows: [r.update(group=r["clip"]) for r in rows if r["dataset"] == "auav"])),
        ("sampling_variants", "repeats 0",
         lambda c: _sub(sp5(c) / "sampling" / "uniform_auav" / "recipe.csv", ",4\n", ",0\n")),
        ("sampling_variants", "recipe uses val clip",
         lambda c: _sub(sp5(c) / "sampling" / "uniform_auav" / "recipe.csv", "rgbt,R4_1", "rgbt,R2_1")),
        ("sampling_variants", "recipe.yaml sha wrong",
         lambda c: _sub(sp5(c) / "sampling" / "uniform_auav" / "recipe.yaml", "sha256: ", "sha256: 00")),
        ("sampling_variants", "expanded list one line short",
         lambda c: (lambda p: p.write_text("".join(open(p).readlines()[1:])))(c.lists_dir("v5") / "sampling" / "uniform_auav" / "train.txt")),
        ("sampling_variants", "only one variant",
         lambda c: shutil.rmtree(sp5(c) / "sampling" / "uniform_auav")),
        ("reproducible", "freeze sha wrong",
         lambda c: _sub(c.A / "prep" / "freeze.yaml", f"train/{V1}/infrared.mp4: ", f"train/{V1}/infrared.mp4: 00")),
        ("reproducible", "re-conversion differs by one pixel",
         lambda c: (c.repo / "tools" / "FLIP").write_text("")),
        ("labels_match_frames_csv", "size_px wrong",
         lambda c: _edit_csv(c.A / "frames.csv", lambda rows: rows[0].update(size_px="30"))),
        ("labels_match_frames_csv", "flag=1 without reason",
         lambda c: _edit_csv(c.A / "frames.csv", lambda rows: rows[5].update(flag="1", flag_reason=""))),
        ("labels_match_frames_csv", "dropped frame has a PNG",
         lambda c: shutil.copy(_first_png(c), _first_png(c, frame=280))),
        ("labels_match_frames_csv", "drone_in_label=0 but label has a line",
         lambda c: _edit_csv(c.A / "frames.csv", lambda rows: rows[0].update(drone_in_label="0"))),
        ("labels_match_frames_csv", "dropped video has PNG folder",
         lambda c: (c.A / "fusion_v5" / "images" / V4).mkdir()),
        ("labels_match_frames_csv", "dropped_frames row missing (frame unaccounted)",
         lambda c: _edit_csv(c.A / "dropped_frames.csv", lambda rows: rows.pop())),
        ("stated_status", "pending text missing",
         lambda c: (c.A / "DATASET_CARD.md").write_text("Status: draft.\n")),
        ("stated_status", "bare approved",
         lambda c: (c.A / "DATASET_CARD.md").write_text("pending human review. Approved for training.\n")),
    ]
    return cases


def selftest(data):
    base = Path(data) / "anti-uav" / "work" / "verify" / "fixture"
    assert str(base).endswith("work/verify/fixture")
    if base.exists():
        shutil.rmtree(base)
    good_root = base / "good"
    ctx = gen_fixture(good_root)
    # analytic sanity of the fixture fit
    f = fit_video(*[__import__("json").load(open(ctx.A / "raw" / "train" / FIX_VIDEOS[0][0] / n)) for n in ("infrared.json", "visible.json")])
    assert abs(f["s"] - 0.3333) < 1e-9 and abs(f["tx"] - 10) < 1e-6 and abs(f["ty"] + 5) < 1e-6 and f["res"] < 1e-6, f
    fails = 0
    print("== good fixture ==")
    good = run_checks(ctx)
    for name, ok, msg in good:
        print(("ok   " if ok else "BAD  ") + fmt(name, ok, msg)[:300])
        fails += (not ok)
    print("== bad cases (each must FAIL its check) ==")
    for i, (check, label, mut) in enumerate(bad_cases()):
        root = base / f"bad_{i:02d}"
        shutil.copytree(good_root, root, symlinks=True)
        # rebase absolute paths stored in fusion_all.txt and in lists
        old, new = str(good_root / "data"), str(root / "data")
        for p in [root / "data" / "anti-uav" / "fusion_all.txt"]:
            p.write_text(p.read_text().replace(old, new))
        c2 = Ctx(root / "repo", root / "data")
        # relative lines stay valid after copy; the rerun stub reads from c2.data via env
        mut(c2)
        ok, msg = run_checks(c2, only={check})[0][1:]
        verdict = "ok   " if not ok else "BAD  (did not fail)"
        print(f"{verdict} {check} / {label}: {'FAIL' if not ok else 'PASS'} {msg[:160]}")
        fails += ok
    print(f"selftest: {'all expectations met' if not fails else f'{fails} unexpected results'}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("EMBML_DATA") or DEFAULT_DATA)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest(a.data))
    ctx = Ctx(a.repo, a.data, a.quick)
    res = run_checks(ctx)
    for r in res:
        print(fmt(*r), flush=True)
    nf = sum(1 for r in res if not r[1])
    print(f"SUMMARY: {len(res) - nf} PASS, {nf} FAIL of {len(res)} checks")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
