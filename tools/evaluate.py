"""Evaluate trained models on one split and one class (default drone): numbers, figures, a report.

    export EMBML_DATA=~/ias0360/data
    python tools/evaluate.py fusion_v4_e30_s0                      # one run, val, drone
    python tools/evaluate.py fusion_v4_e30_s0 --class plane
    python tools/evaluate.py fusion_v4_e30_s0 fusion_v4_sc01_e30_s0 fusion_v4_sc01_mo05_e30_s0   # compare
    python tools/evaluate.py fusion_v4_e30_s0 --split test --thr 0.05   # test: threshold fixed from val

If runs/<run>/preds_<split>_<weights>[_<imgsz>].csv is missing it is made first (tools/predict.py;
--no-predict stops that). With several runs the first one is the baseline: every run is evaluated, then
one table compares them.

Ground truth: the label files the run was trained on (fusion_<labels>/labels), label version from
runs/<run>/split_info.yaml. A prediction is a hit if its class is the chosen class and it overlaps a
still unmatched box of that class with IoU >= 0.5 or centre distance <= 4 px (lenient, tiny boxes);
the strict rule is IoU >= 0.5 only, reported next to it. One prediction per box, highest confidence
first. Unlike the Ultralytics val, one box has one class: a "plane" prediction on a drone is not a drone.

Output, per run, in runs/<run>/eval/<split>_<class>_<weights>[_<imgsz>]/:
  report.md              all tables below
  confusion.png          all classes, by row and by column
  size.png               true size against found / weak box / no box, and predicted sizes
  pr.png                 precision-recall (AP lenient and strict) and F1 against threshold
  gallery_false_alarms.png, gallery_missed.png   crops, RGB and IR side by side
                         (green = label, red = prediction)
Report: threshold sweep, AP, recall by size / light / session (and macro average over sessions) /
IR contrast / clutter, per clip, missed boxes (what happened to them), false alarms (what they sit
on, split by frames with and without the class), 95% interval from resampling clips, cost (size,
parameters, ms per frame on this computer).

The threshold is the one with the best F1 on this split, or --thr. For a final result choose it on
val and pass it with --thr on test, so that test does not tune it.
"""

import argparse
import ast
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image

import eval_plots as P
from common import data_dir
from predict import load as load_input
from predict import preds_path, run_predict

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / ("metadata" if (ROOT / "metadata").exists() else "Metadata")  # the folder was renamed
NAMES = ["ship", "car", "cyclist", "pedestrian", "bus", "drone", "plane"]
THRESHOLDS = [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
BINS = [0, 6, 8, 12, 16, 24, 1000]
BIN_NAMES = ["<6", "6-8", "8-12", "12-16", "16-24", "24+"]
GT_EDGES = [0, 4, 6, 7, 8, 9, 10, 12, 16, 24, 32, 64, 1000]
PRED_EDGES = [0, 6, 8, 10, 12, 14, 16, 20, 24, 32, 64, 1000]
IOU, CENTRE = 0.5, 4.0
MAX_LOOP = 5000  # per-box loops (missed boxes, false alarms) look at most this many
COLS = ["x1", "y1", "x2", "y2"]


# ---------------------------------------------------------------- data

def read_labels(label_dir, frames, size):
    """All label boxes of the given frames as a table of pixel boxes."""
    w, h = size
    rows = []
    for clip, frame in frames:
        f = label_dir / clip / f"{frame}.txt"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            c, cx, cy, bw, bh = line.split()[:5]
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            rows.append((clip, frame, int(c), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    gt = pd.DataFrame(rows, columns=["clip", "frame", "cls", "x1", "y1", "x2", "y2"])
    gt["size"] = np.sqrt((gt.x2 - gt.x1) * (gt.y2 - gt.y1))
    return gt


def by_frame(df):
    """{(clip, frame): rows}, original index kept."""
    return {k: g for k, g in df.groupby(["clip", "frame"], sort=False)}


def overlap(a, b, lenient=True):
    """Boxes a (n,4) against b (m,4): bool (n,m) 'IoU >= 0.5 (or centres <= 4 px if lenient)', and the IoU."""
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    iou = inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
    ok = iou >= IOU
    if lenient:
        dx = (a[:, None, 0] + a[:, None, 2]) / 2 - (b[None, :, 0] + b[None, :, 2]) / 2
        dy = (a[:, None, 1] + a[:, None, 3]) / 2 - (b[None, :, 1] + b[None, :, 3]) / 2
        ok = ok | (np.hypot(dx, dy) <= CENTRE)
    return ok, iou


def match_once(pred, gtc, cid, lenient):
    """Match the predictions of class cid (all confidences) to the boxes of that class, highest confidence
    first, frame by frame. Matching at a higher threshold is the same matching with the low ones left out,
    so one pass gives every threshold: returns (tp flag per prediction, matching confidence per box or NaN)."""
    pc = pred[pred.cls == cid]
    tp_idx, conf_at = [], {}
    gf = by_frame(gtc)
    for key, pg in pc.groupby(["clip", "frame"], sort=False):
        g = gf.get(key)
        if g is None:
            continue
        pg = pg.sort_values("conf", ascending=False)
        ok, iou = overlap(pg[COLS].to_numpy(), g[COLS].to_numpy(), lenient)
        used = np.zeros(len(g), bool)
        for i, idx in enumerate(pg.index):
            cand = np.where(ok[i] & ~used)[0]
            if len(cand):
                j = cand[np.argmax(iou[i, cand])]
                used[j] = True
                tp_idx.append(idx)
                conf_at[g.index[j]] = pg.conf.iloc[i]
    gconf = pd.Series(np.nan, index=gtc.index)
    for k, v in conf_at.items():
        gconf[k] = v
    tp = pd.Series(pc.index.isin(tp_idx), index=pc.index)
    return tp, gconf


def average_precision(conf, tp, n_gt):
    """All-point AP and the curve, from predictions sorted by confidence."""
    order = np.argsort(-conf.to_numpy(), kind="stable")
    t = tp.to_numpy()[order].astype(float)
    ctp, cfp = np.cumsum(t), np.cumsum(1 - t)
    rec, prec = ctp / max(n_gt, 1), ctp / np.maximum(ctp + cfp, 1e-9)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    r = np.concatenate([[0], rec])
    ap = float(np.sum((r[1:] - r[:-1]) * env))
    return ap, rec, prec


def prf(tp, fp, n_gt):
    rec = tp / max(n_gt, 1)
    prec = tp / max(tp + fp, 1)
    return rec, prec, 2 * rec * prec / max(rec + prec, 1e-9)


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return str(int(v)) if float(v).is_integer() else f"{v:.3f}"
    return str(v)


def md_table(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in r) + " |")
    return "\n".join(lines)


def trim(table):
    """Drop empty bins at both ends."""
    nz = np.where(table.sum(axis=1).to_numpy() > 0)[0]
    return table.iloc[nz[0]:nz[-1] + 1] if len(nz) else table


def bin_labels(index):
    return [f"{int(i.left)}-{int(i.right)}" if i.right < 1000 else f"{int(i.left)}+" for i in index]


# ---------------------------------------------------------------- pieces of the report

def visibility(gc, info, data):
    """IR contrast and clutter of each drone box from the metadata, or (None, why not)."""
    f = META / "boxes_drone.csv"
    if not f.exists():
        return None, f"{f} not found"
    mi = yaml.safe_load((META / "info.yaml").read_text()).get("labels", {}).get("rgbt")
    if mi != info["labels"]:
        li = data / "rgbt-tiny" / f"yolo_{info['labels']}" / "labels_info.txt"
        if not (li.exists() and "fixes_rows: 0" in li.read_text()):  # v1 without fixes is v0
            return None, (f"metadata was built from labels {mi}, the run uses {info['labels']}: "
                          f"python tools/build_all.py {info['labels']}")
    b = pd.read_csv(f)
    b = b[(b.modality == "ir") & (b.dataset == "rgbt")].copy()
    b["frame"] = b.frame.astype(int).map("{:05d}".format)
    m = gc.reset_index().merge(b[["clip", "frame", "x1", "y1", "ir_contrast", "ir_clutter"]],
                               on=["clip", "frame"], suffixes=("", "_b"))
    m["d"] = np.hypot(m.x1 - m.x1_b, m.y1 - m.y1_b)
    m = m[m.d < 2].sort_values("d").drop_duplicates("index").set_index("index")
    return m[["ir_contrast", "ir_clutter"]], ""


def terciles(gc, col, name):
    s = gc[col].dropna()
    if s.nunique() < 3:
        return ""
    q = pd.qcut(gc[col], 3, labels=["low", "mid", "high"], duplicates="drop")
    e = s.quantile([1 / 3, 2 / 3]).round(1).tolist()
    t = gc.groupby(q, observed=True).hit.agg(["mean", "size"]).reset_index()
    t.columns = [name, "recall", "boxes"]
    return f"{name} terciles (edges {e[0]} and {e[1]}):\n\n{md_table(t)}\n\n"


def confusion_matrix(gt, pred, thr):
    k = len(NAMES)
    M = np.zeros((k + 1, k + 1), int)  # rows true, columns predicted; last = background
    gf, pf = by_frame(gt), by_frame(pred[pred.conf >= thr])
    for key in set(gf) | set(pf):
        g, p = gf.get(key), pf.get(key)
        if g is None:
            for c in p.cls:
                M[k, int(c)] += 1
            continue
        if p is None:
            for c in g.cls:
                M[int(c), k] += 1
            continue
        p = p.sort_values("conf", ascending=False)
        ok, iou = overlap(p[COLS].to_numpy(), g[COLS].to_numpy())
        used = np.zeros(len(g), bool)
        gc_, pc_ = g.cls.to_numpy(), p.cls.to_numpy()
        for i in range(len(p)):
            cand = np.where(ok[i] & ~used)[0]
            if len(cand):
                j = cand[np.argmax(iou[i, cand])]
                used[j] = True
                M[gc_[j], int(pc_[i])] += 1
            else:
                M[k, int(pc_[i])] += 1
        for j in np.where(~used)[0]:
            M[gc_[j], k] += 1
    return M


def model_cost(run, info, weights, device, imgsz, pathmap):
    """File size, parameters and ms per frame (preprocess, model, NMS) on this computer."""
    from ultralytics import YOLO

    w = run / "weights" / f"{weights}.pt"
    model = YOLO(w)
    params = sum(p.numel() for p in model.model.parameters())
    keys = list(pathmap)[:: max(1, len(pathmap) // 40)][:40]
    imgs = [load_input(pathmap[k], info["images"]) for k in keys]
    for im in imgs[:5]:
        model.predict(im, imgsz=imgsz, conf=0.25, verbose=False, device=device)
    t0 = time.perf_counter()
    for im in imgs:
        model.predict(im, imgsz=imgsz, conf=0.25, verbose=False, device=device)
    ms = (time.perf_counter() - t0) / len(imgs) * 1000
    return dict(file_mb=round(w.stat().st_size / 1e6, 1), params_m=round(params / 1e6, 2), ms=round(ms, 1))


def read_settings(run):
    f = run / "run_info.yaml"
    out = {}
    if f.exists():
        for line in f.read_text().splitlines():
            if line.startswith("settings:"):
                try:
                    out = ast.literal_eval(line.split(":", 1)[1].strip())
                except (ValueError, SyntaxError):
                    pass
            if line.startswith("aug_channels:"):
                out["aug_channels"] = line.split(":", 1)[1].strip() == "True"
    return out


# ---------------------------------------------------------------- one run

def evaluate_run(run_name, a):
    run = ROOT / "runs" / run_name
    info = yaml.safe_load((run / "split_info.yaml").read_text())
    data = data_dir(a.data)
    cid = NAMES.index(a.cls)
    tag = "" if a.imgsz == 640 else f"_{a.imgsz}"
    out = run / "eval" / f"{a.split}_{a.cls}_{a.weights}{tag}"
    out.mkdir(parents=True, exist_ok=True)

    pf_path = preds_path(run, a.split, a.weights, a.imgsz)
    if not pf_path.exists():
        if a.no_predict:
            raise SystemExit(f"{pf_path} is missing (and --no-predict is set)")
        run_predict(run_name, a.split, a.weights, a.data, a.device, a.imgsz)
    pred = pd.read_csv(pf_path, dtype={"frame": str})

    lst = data / "rgbt-tiny/splits" / info["split"] / f"labels_{info['labels']}" / "fusion" / f"{a.split}.txt"
    paths = [(lst.parent / line).resolve() for line in lst.read_text().split()]
    pathmap = {(q.parent.name, q.stem): q for q in paths}
    frames = list(pathmap)
    size = Image.open(paths[0]).size
    gt = read_labels(data / "rgbt-tiny" / f"fusion_{info['labels']}" / "labels", frames, size)
    gc = gt[gt.cls == cid].copy()
    if gc.empty:
        raise SystemExit(f"no '{a.cls}' boxes in {a.split}")
    n_frames, n_gt = len(frames), len(gc)

    clips = pd.read_csv(META / "clips.csv").set_index("clip")["session"]
    sess = pd.read_csv(META / "sessions.csv").set_index("session")["light"]
    gc["session"] = gc["clip"].map(clips)
    gc["light"] = gc["session"].map(sess)
    gc["bin"] = pd.cut(gc["size"], BINS, labels=BIN_NAMES, right=False)
    frame_session = pd.Series([clips.get(c) for c, _ in frames])

    # -- matching, once per rule
    pc = pred[pred.cls == cid]
    tp_l, gconf_l = match_once(pred, gc, cid, True)
    tp_s, gconf_s = match_once(pred, gc, cid, False)

    def at(thr, tp):
        m = pc.conf >= thr
        t = int(tp[m].sum())
        return t, int(m.sum()) - t

    sweep = []
    for thr in THRESHOLDS:
        t, f = at(thr, tp_l)
        r, pr, f1 = prf(t, f, n_gt)
        ts, fs = at(thr, tp_s)
        _, _, f1s = prf(ts, fs, n_gt)
        sweep.append(dict(conf=thr, recall=round(r, 3), precision=round(pr, 3), F1=round(f1, 3),
                          false_alarms=f, per_frame=round(f / n_frames, 3), F1_strict=round(f1s, 3)))
    sw = pd.DataFrame(sweep)
    thr = a.thr if a.thr is not None else float(sw.loc[sw.F1.idxmax(), "conf"])
    thr_note = "given with --thr" if a.thr is not None else "best F1 on this split"
    t_l, f_l = at(thr, tp_l)
    rec, prec, f1 = prf(t_l, f_l, n_gt)
    ts, fs = at(thr, tp_s)
    _, _, f1_s = prf(ts, fs, n_gt)
    ap_l, rec_c, prec_c = average_precision(pc.conf, tp_l, n_gt)
    ap_s, _, _ = average_precision(pc.conf, tp_s, n_gt)
    gc["hit"] = (gconf_l >= thr)
    fa = pc[(pc.conf >= thr) & ~tp_l].copy()

    # -- false alarms: with / without the class in the frame
    has_keys = set(zip(gc["clip"], gc["frame"]))
    n_has = len(has_keys & set(frames))
    fa["has"] = [(c, f) in has_keys for c, f in zip(fa["clip"], fa["frame"])]
    fa_free, fa_has = int((~fa.has).sum()), int(fa.has.sum())

    md = [f"# {run_name}  |  {a.split}  |  class {a.cls}", "",
          f"weights {a.weights}.pt, input {a.imgsz}, labels {info['labels']}, split {info['split']}, "
          f"images {info['images']}. {n_gt} {a.cls} boxes in {gc['clip'].nunique()} clips, {n_frames} frames.", "",
          f"**Threshold {thr}** ({thr_note}): recall {rec:.3f}, precision {prec:.3f}, **F1 {f1:.3f}** "
          f"(strict IoU rule: F1 {f1_s:.3f}), false alarms {f_l} = {f_l / n_frames:.3f} per frame. "
          f"**AP** {ap_l:.3f} (strict {ap_s:.3f}).", ""]
    md += ["## Threshold sweep", "", md_table(sw), ""]

    # -- recall breakdowns
    def part(col, title):
        t = gc.groupby(col, observed=True).hit.agg(["mean", "size"]).reset_index()
        t.columns = [title, "recall", "boxes"]
        return t

    by_size, by_light, by_sess = part("bin", "size px"), part("light", "light"), part("session", "session")
    fa_sess = fa.assign(session=fa["clip"].map(clips)).groupby("session").size()
    n_sess = frame_session.value_counts()
    by_sess["false alarms/frame"] = [round(fa_sess.get(s, 0) / max(n_sess.get(s, 1), 1), 3) for s in by_sess["session"]]
    by_sess.insert(1, "light", by_sess["session"].map(sess))
    macro = by_sess["recall"].mean()
    md += [f"## Recall at threshold {thr}", "", "By size (sqrt of box area):", "", md_table(by_size), "",
           "By light:", "", md_table(by_light), "",
           f"By session (macro average over {len(by_sess)} sessions: **{macro:.3f}**, against {gc.hit.mean():.3f} "
           f"over all boxes):", "", md_table(by_sess), ""]

    if a.cls == "drone":
        vis, why = visibility(gc, info, data)
        if vis is None:
            md += ["## Visibility", "", f"skipped: {why}", ""]
        else:
            gc = gc.join(vis)
            md += ["## Visibility (IR contrast and clutter, from the metadata)", "",
                   f"{gc.ir_contrast.notna().sum()} of {n_gt} boxes joined.", "",
                   terciles(gc, "ir_contrast", "IR contrast"), terciles(gc, "ir_clutter", "IR clutter")]

    # -- per clip
    cl = gc.groupby("clip").agg(session=("session", "first"), boxes=("hit", "size"), found=("hit", "mean"),
                                size=("size", "median")).round(3)
    md += ["## By clip (share of the boxes found)", "",
           f"{int((cl.found > 0).sum())} of {len(cl)} clips have at least one box found; "
           f"{int((cl.found >= 0.3).sum())} at least 30%; {int((cl.found >= 0.7).sum())} at least 70%.", ""]
    if len(cl) <= 40:
        md += [md_table(cl.reset_index()), ""]

    # -- what happened to missed boxes
    miss = gc[~gc.hit]
    sample = miss.sample(MAX_LOOP, random_state=0) if len(miss) > MAX_LOOP else miss
    any_f = by_frame(pred[pred.conf >= thr])
    low_f = by_frame(pred[(pred.conf < thr) & (pred.cls == cid)])
    fate = {}
    for idx, r in sample.iterrows():
        box = np.array([[r.x1, r.y1, r.x2, r.y2]])
        label = "no box"
        pg = any_f.get((r["clip"], r["frame"]))
        if pg is not None:
            ok, _ = overlap(pg[COLS].to_numpy(), box)
            h = pg[ok[:, 0]]
            if len(h):
                label = f"called {NAMES[int(h.sort_values('conf').iloc[-1].cls)]}"
        if label == "no box":
            lg = low_f.get((r["clip"], r["frame"]))
            if lg is not None and overlap(lg[COLS].to_numpy(), box)[0].any():
                label = "weak box (below threshold)"
        fate[idx] = label
    gc["fate"] = pd.Series(fate)
    ms_ = gc.loc[sample.index]
    ft = ms_.fate.value_counts().rename_axis("missed box").reset_index(name="count")
    note = f" (sample of {len(sample)})" if len(miss) > MAX_LOOP else ""
    md += [f"## Missed {a.cls} boxes ({len(miss)}){note}", "", md_table(ft), ""]
    if len(ft):
        ct = pd.crosstab(ms_["bin"].astype(str), ms_.fate)
        ct = ct.reindex([b for b in BIN_NAMES if b in ct.index]).reset_index()
        ct.columns = ["size px"] + list(ct.columns[1:])
        md += ["By size:", "", md_table(ct), ""]

    # -- what false alarms sit on
    other_f, same_f = by_frame(gt[gt.cls != cid]), by_frame(gc)
    fa_loop = fa.sample(MAX_LOOP, random_state=0) if len(fa) > MAX_LOOP else fa
    where = {}
    for idx, r in fa_loop.iterrows():
        box = np.array([[r.x1, r.y1, r.x2, r.y2]])
        label = "background (nothing labelled)"
        g = other_f.get((r["clip"], r["frame"]))
        if g is not None:
            ok, _ = overlap(box, g[COLS].to_numpy())
            if ok.any():
                label = "on a " + NAMES[int(g.cls.iloc[int(np.argmax(ok[0]))])]
        if label.startswith("background"):
            g = same_f.get((r["clip"], r["frame"]))
            if g is not None and overlap(box, g[COLS].to_numpy())[0].any():
                label = f"extra box on a {a.cls} already found"
        where[idx] = label
    fa["where"] = pd.Series(where)
    wt = fa["where"].value_counts().rename_axis("false alarm").reset_index(name="count")
    md += [f"## False alarms ({len(fa)})", "",
           f"In frames without a {a.cls}: **{fa_free}** = {fa_free / max(n_frames - n_has, 1):.3f} per frame "
           f"({n_frames - n_has} frames). In frames with one: {fa_has} = {fa_has / max(n_has, 1):.3f} per frame "
           f"({n_has} frames).", "", md_table(wt), "",
           "'background' means no labelled box there: a bird, a cloud, an unlabelled object, or a missing label. "
           "Look at gallery_false_alarms.png.", ""]

    # -- interval over clips
    per = {}
    fa_clip = fa["clip"].value_counts()
    for c, g in gc.groupby("clip"):
        per[c] = (int(g.hit.sum()), len(g), int(fa_clip.get(c, 0)))
    arr = np.array(list(per.values()), float)
    rng = np.random.default_rng(0)
    rs = []
    for _ in range(a.boot):
        s = arr[rng.integers(0, len(arr), len(arr))]
        rs.append(prf(s[:, 0].sum(), s[:, 2].sum(), s[:, 1].sum()))
    lo, hi = np.percentile(np.array(rs), [2.5, 97.5], axis=0)
    md += [f"## 95% interval (resampling {len(arr)} clips that have {a.cls} boxes)", "",
           md_table(pd.DataFrame([("recall", f"{lo[0]:.3f} to {hi[0]:.3f}"), ("precision", f"{lo[1]:.3f} to {hi[1]:.3f}"),
                                  ("F1", f"{lo[2]:.3f} to {hi[2]:.3f}")], columns=["", "interval"])), "",
           f"The clip, not the box, is the independent unit; with {len(arr)} clips the interval is wide and the "
           f"result depends on which clips are in the split.", ""]

    # -- cost
    cost = model_cost(run, info, a.weights, a.device, a.imgsz, pathmap)
    md += ["## Cost", "", md_table(pd.DataFrame([cost])), "",
           f"ms is per frame (preprocess, model, NMS) on this computer, `--device {a.device}`; "
           "not the speed on the Pi or the Hailo.", ""]

    # -- figures
    M = confusion_matrix(gt, pred, thr)
    P.confusion(M, NAMES, f"{run_name}  {a.split}  confidence >= {thr}, one class per box", out / "confusion.png")

    state = pd.Series(np.where(gconf_l >= thr, "found", np.where(gconf_l.notna(), "weak", "none")), index=gc.index)
    gt_tab = pd.crosstab(pd.cut(gc["size"], GT_EDGES, right=False), state)
    gt_tab = trim(gt_tab.reindex(columns=["found", "weak", "none"], fill_value=0))
    gt_tab.index = bin_labels(gt_tab.index)
    pp = pc[pc.conf >= thr].copy()
    pp["s"] = np.sqrt((pp.x2 - pp.x1) * (pp.y2 - pp.y1))
    pr_tab = pd.crosstab(pd.cut(pp["s"], PRED_EDGES, right=False), tp_l[pp.index].map({True: "tp", False: "fp"}))
    pr_tab = trim(pr_tab.reindex(columns=["tp", "fp"], fill_value=0))
    pr_tab.index = bin_labels(pr_tab.index)
    P.size_chart(gt_tab, pr_tab, a.cls, thr, out / "size.png")

    step = max(1, len(rec_c) // 3000)
    curve = dict(name=run_name, recall=rec_c[::step], precision=prec_c[::step], ap=ap_l, best=(rec, prec),
                 f1_thr=list(zip(sw.conf, sw.F1)))
    P.pr_chart([curve], out / "pr.png", f"{a.cls}, {a.split}")

    tiles = []
    for idx, r in fa.sort_values("conf", ascending=False).head(12).iterrows():
        img = cv2.imread(str(pathmap[(r["clip"], r["frame"])]), cv2.IMREAD_UNCHANGED)
        g = gt[(gt["clip"] == r["clip"]) & (gt["frame"] == r["frame"])]
        boxes = [((q.x1, q.y1, q.x2, q.y2), (0, 200, 0)) for q in g.itertuples()]
        boxes.append(((r.x1, r.y1, r.x2, r.y2), (255, 0, 0)))
        tiles.append(P.tile(img, (r.x1, r.y1, r.x2, r.y2), boxes,
                            f"{r['clip']} {r['frame']} conf {r.conf:.2f} {str(r['where'])[:22]}"))
    P.gallery(tiles, out / "gallery_false_alarms.png")
    tiles = []
    for idx, r in miss.sample(min(12, len(miss)), random_state=0).iterrows():
        img = cv2.imread(str(pathmap[(r["clip"], r["frame"])]), cv2.IMREAD_UNCHANGED)
        p_ = pc[(pc["clip"] == r["clip"]) & (pc["frame"] == r["frame"]) & (pc.conf >= 0.01)]
        boxes = [((r.x1, r.y1, r.x2, r.y2), (0, 200, 0))] + [((q.x1, q.y1, q.x2, q.y2), (255, 0, 0)) for q in p_.itertuples()]
        tiles.append(P.tile(img, (r.x1, r.y1, r.x2, r.y2), boxes,
                            f"{r['clip']} {r['frame']} size {r['size']:.1f} {str(gc.at[idx, 'fate'])[:20]}"))
    P.gallery(tiles, out / "gallery_missed.png")

    md += ["## Figures", "", "- confusion.png: all classes", "- size.png: true size against found / weak / no box",
           "- pr.png: precision-recall and F1 against threshold",
           "- gallery_false_alarms.png: most confident false alarms (green label, red prediction)",
           f"- gallery_missed.png: random missed {a.cls} boxes (green label, red predictions with conf >= 0.01)", ""]
    (out / "report.md").write_text("\n".join(md))
    sw.to_csv(out / "sweep.csv", index=False)

    size_rec = {f"recall {b}": round(float(v), 3) for b, v in zip(by_size["size px"], by_size["recall"])}
    summary = dict(run=run_name, thr=thr, F1=round(f1, 3), F1_strict=round(f1_s, 3), AP=round(ap_l, 3),
                   recall=round(rec, 3), precision=round(prec, 3), fa_per_frame=round(f_l / n_frames, 3),
                   fa_free=round(fa_free / max(n_frames - n_has, 1), 3), macro_recall=round(macro, 3),
                   **size_rec, ms=cost["ms"], params_m=cost["params_m"], file_mb=cost["file_mb"])
    print(f"{run_name}: F1 {f1:.3f} at conf {thr}, recall {rec:.3f}, precision {prec:.3f}, AP {ap_l:.3f}"
          f" -> {out / 'report.md'}")
    return summary, curve, read_settings(run)


# ---------------------------------------------------------------- compare

def compare(results, a):
    first = results[0][0]["run"]
    rows = pd.DataFrame([r[0] for r in results])
    delta = rows.copy()
    for c in rows.columns:
        if c not in ("run", "thr", "ms", "params_m", "file_mb"):
            delta[c] = (rows[c] - rows[c].iloc[0]).round(3)
    s0 = results[0][2]
    diffs = []
    for r in results:
        d = {k: v for k, v in r[2].items() if s0.get(k) != v}
        d.update({k: "missing" for k in s0 if k not in r[2]})
        diffs.append(f"`{d}`" if d else "same as the baseline")
    tag = "" if a.imgsz == 640 else f"_{a.imgsz}"
    out = ROOT / "runs" / first / "eval"
    stem = f"compare_{a.split}_{a.cls}_{a.weights}{tag}"
    md = [f"# Compare  |  {a.split}  |  class {a.cls}  |  baseline {first}", "",
          "Each run at its own best-F1 threshold" + (f", all at --thr {a.thr}" if a.thr is not None else "") + ".", "",
          md_table(rows), "", "Difference from the baseline (first row):", "", md_table(delta), "",
          "Settings that differ from the baseline:", ""]
    md += [f"- {r[0]['run']}: {d}" for r, d in zip(results, diffs)]
    md += ["", "One seed per run: a difference smaller than the seed to seed noise is not a result "
           "(run the baseline with a second seed to see the noise).", ""]
    (out / f"{stem}.md").write_text("\n".join(md))
    P.pr_chart([r[1] for r in results], out / f"{stem}.png", f"{a.cls}, {a.split}")
    print("\n" + "\n".join(md))
    print(f"wrote {out / (stem + '.md')}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run names (folders in runs/); the first is the baseline in a comparison")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--weights", default="last", choices=["last", "best"])
    p.add_argument("--imgsz", type=int, default=640, help="input size of the predictions (see predict.py)")
    p.add_argument("--class", dest="cls", default="drone", choices=NAMES)
    p.add_argument("--thr", type=float, help="fixed threshold (default: best F1 on this split)")
    p.add_argument("--data", help="data folder (default: environment variable EMBML_DATA)")
    p.add_argument("--device", default="0", help="for predictions and the speed test (cpu or 0)")
    p.add_argument("--no-predict", action="store_true", help="do not make missing predictions")
    p.add_argument("--boot", type=int, default=1000, help="clip resamples for the interval")
    a = p.parse_args()
    results = [evaluate_run(r, a) for r in a.runs]
    if len(results) > 1:
        compare(results, a)


if __name__ == "__main__":
    main()
