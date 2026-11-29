"""Evaluate cross-validation runs (splits cv1_f0..f2 and variants) as ONE out-of-fold result.

    python tools/evaluate_cv.py cv1 cv1v5 cv1ch cv1rd --seeds 0 1 2 --thr 0.05 --flag S005 S018 --name first
    python tools/evaluate_cv.py cv1 --seeds 0 --no-predict

A run is `fusion_<tag>_f<k>_e30_s<seed>`, its split `splits/<tag>_f<k>`. For every tag and seed the three fold models are each
judged on their own validation sessions (the ones they did not train on), and the three results are put together: every
validation session is judged exactly once, by a model that never saw it. Why this and not one F1 per fold:

  - Drone and false alarm are measured apart. Recall is counted only on the drone sessions (frames with drone labels, the same
    boxes whatever the fold). False alarms are counted per frame on the drone-free sessions, which are also each in one fold, so
    one number covers all of them. A fold's F1 used to depend on which plane sessions (S029, S033) happened to land in its val.
  - The interval comes from resampling SESSIONS, not boxes or frames: a session is the independent unit (boxes of one clip are
    nearly the same picture). With 6 drone sessions it is wide, and that is the honest size of the uncertainty.
  - Sessions given with --flag (default S005, S018: the labels are off the bright IR blob, or the drone is not visible) are also
    reported left out, so that label noise is not read as model failure.
  - A threshold-free number: recall at a false alarm budget (per drone-free frame), from the pooled predictions.
Caveat: the three fold models have their own confidence scale, so a pooled threshold or AP is an approximation.

Matching is the one of tools/evaluate.py (IoU >= 0.5 or centres within 4 px = lenient; strict is IoU only). Drone boxes are the
IR labels of metadata/boxes_drone.csv. Output: runs/_cv/<name>/report.md and per_session.csv.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as ev
from common import data_dir
from predict import preds_path, run_predict

ROOT = Path(__file__).resolve().parents[1]
META = ev.META
BUDGETS = [0.01, 0.05]


def load_tables(data):
    clips = pd.read_csv(META / "clips.csv", dtype={"clip": str})
    sess_of = dict(zip(clips["clip"], clips["session"]))
    frames = pd.read_csv(META / "frames.csv")
    boxes = pd.read_csv(META / "boxes_drone.csv")
    boxes = boxes[(boxes["dataset"] == "rgbt") & (boxes["modality"] == "ir")].copy()
    boxes["cls"] = 5
    return sess_of, frames, boxes.reset_index(drop=True)


def fold_val(tag, k):
    a = pd.read_csv(ROOT / "splits" / f"{tag}_f{k}" / "assignment.csv")
    return sorted(a[(a["split"] == "val") & (a["dataset"] == "rgbt")]["clip"])


def fa_type(fa, label_dir):
    """Name of what a false alarm sits on: a label of another class (lenient overlap) or 'background'."""
    out = pd.Series("background", index=fa.index)
    for (clip, frame), g in fa.groupby(["clip", "frame"]):
        lab = ev.read_labels(label_dir, [(clip, f"{frame:05d}")], (640, 512))
        lab = lab[lab["cls"] != 5]
        if lab.empty:
            continue
        ok, iou = ev.overlap(g[ev.COLS].to_numpy(), lab[ev.COLS].to_numpy(), True)
        for i, idx in enumerate(g.index):
            if ok[i].any():
                out[idx] = ev.NAMES[int(lab["cls"].iloc[int(np.argmax(np.where(ok[i], iou[i], -1)))])]
    return out


def score_fold(run, clips, sess_of, frames, boxes, thr, predict, data, device):
    path = preds_path(ROOT / "runs" / run, "val", "last", 640)
    if not path.exists():
        if not predict:
            raise SystemExit(f"{path} is missing (run without --no-predict, or tools/predict.py)")
        run_predict(run, "val", "last", str(data), device, 640)
    p = pd.read_csv(path)
    p = p[p["cls"] == 5].reset_index(drop=True)
    fr = frames[frames["clip"].isin(clips)]
    gt = boxes[boxes["clip"].isin(clips)].reset_index(drop=True)
    tp, gconf = ev.match_once(p, gt[["clip", "frame", "cls", "x1", "y1", "x2", "y2"]], 5, True)
    tps, gconf_s = ev.match_once(p, gt[["clip", "frame", "cls", "x1", "y1", "x2", "y2"]], 5, False)
    p["tp"] = tp.to_numpy()
    p["session"] = p["clip"].map(sess_of)
    gt["conf"] = gconf.to_numpy()
    gt["conf_s"] = gconf_s.to_numpy()
    gt["session"] = gt["clip"].map(sess_of)
    fr = fr.assign(session=fr["clip"].map(sess_of))
    return p, gt, fr


def pooled(parts, thr, budget_list=BUDGETS):
    p = pd.concat([x[0] for x in parts], ignore_index=True)
    gt = pd.concat([x[1] for x in parts], ignore_index=True)
    fr = pd.concat([x[2] for x in parts], ignore_index=True)
    return p, gt, fr


def session_table(p, gt, fr, thr, label_dir):
    keep = p[p["conf"] >= thr]
    fa = keep[~keep["tp"]].copy()
    fa["type"] = fa_type(fa, label_dir) if len(fa) else pd.Series(dtype=str)
    drone_sessions = set(gt["session"])
    rows = []
    for s, f in fr.groupby("session"):
        g = gt[gt["session"] == s]
        a = fa[fa["session"] == s]
        row = dict(session=s, frames=len(f), n_gt=len(g), hit=int((g["conf"] >= thr).sum()), hit_strict=int((g["conf_s"] >= thr).sum()),
                   tp=int(keep[(keep["session"] == s) & keep["tp"]].shape[0]), fa=len(a), has_drone=s in drone_sessions)
        for t, n in a["type"].value_counts().items():
            row["fa_" + t] = int(n)
        rows.append(row)
    t = pd.DataFrame(rows).fillna(0)
    for c in t.columns:
        if c != "session" and c != "has_drone":
            t[c] = t[c].astype(int)
    return t, fa


def summary(t, flag=()):
    d = t[t["n_gt"] > 0]
    free = t[t["n_gt"] == 0]
    keepd = d[~d["session"].isin(flag)]
    out = dict(
        recall=d["hit"].sum() / max(d["n_gt"].sum(), 1), recall_strict=d["hit_strict"].sum() / max(d["n_gt"].sum(), 1),
        recall_ok=keepd["hit"].sum() / max(keepd["n_gt"].sum(), 1),
        fa_free=free["fa"].sum() / max(free["frames"].sum(), 1), fa_drone=d["fa"].sum() / max(d["frames"].sum(), 1))
    tp, fa = t["tp"].sum(), t["fa"].sum()
    prec = tp / max(tp + fa, 1)
    out["precision"] = prec
    out["f1"] = 2 * out["recall"] * prec / max(out["recall"] + prec, 1e-9)
    return out


def boot(t, flag, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = t[t["n_gt"] > 0].reset_index(drop=True)
    free = t[t["n_gt"] == 0].reset_index(drop=True)
    r, f, ro = [], [], []
    for _ in range(n):
        a = d.iloc[rng.integers(0, len(d), len(d))]
        b = free.iloc[rng.integers(0, len(free), len(free))]
        r.append(a["hit"].sum() / max(a["n_gt"].sum(), 1))
        ok = a[~a["session"].isin(flag)]
        ro.append(ok["hit"].sum() / max(ok["n_gt"].sum(), 1) if len(ok) else np.nan)
        f.append(b["fa"].sum() / max(b["frames"].sum(), 1))
    q = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))
    return dict(recall=q(r), recall_ok=q(ro), fa_free=q(f))


def at_budget(p, gt, fr, budget):
    """Recall on the drone sessions at the smallest threshold that keeps false alarms per drone-free frame <= budget."""
    free_s = set(fr["session"]) - set(gt["session"])
    n_free = fr[fr["session"].isin(free_s)].shape[0]
    fp = p[(~p["tp"]) & p["session"].isin(free_s)]
    best = (0.0, np.nan)
    for thr in np.unique(np.concatenate([np.geomspace(0.001, 0.9, 80)])):
        if (fp["conf"] >= thr).sum() / max(n_free, 1) <= budget:
            best = ((gt["conf"] >= thr).sum() / max(len(gt), 1), thr)
            break
    return best


def at_budget_folds(parts, budget):
    """Same as at_budget, but each fold model gets its own threshold (their confidence scales differ): recall pooled over the
    folds, and the false alarm rate per drone-free frame actually reached. The thresholds are picked on the validation negatives
    themselves, so read it as an operating point, not as a test result."""
    hits = n_gt = fa = free = 0
    for p, gt, fr in parts:
        _, thr = at_budget(p, gt, fr, budget)
        if not np.isfinite(thr):
            thr = 1.0
        free_s = set(fr["session"]) - set(gt["session"])
        hits += int((gt["conf"] >= thr).sum()); n_gt += len(gt)
        fa += int(((~p["tp"]) & p["session"].isin(free_s) & (p["conf"] >= thr)).sum()); free += int(fr["session"].isin(free_s).sum())
    return hits / max(n_gt, 1), fa / max(free, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags", nargs="+", help="cv split tags, e.g. cv1 cv1v5 cv1ch")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--flag", nargs="*", default=["S005", "S018"], help="sessions with doubtful labels, also reported left out")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--prefix", default="fusion", help="run name prefix (fusion_<tag>_f<k>_e<epochs>_s<seed>)")
    ap.add_argument("--name", default="cv", help="output folder runs/_cv/<name>")
    ap.add_argument("--no-predict", action="store_true", help="never run predict.py, stop if a predictions file is missing")
    ap.add_argument("--device", default="0")
    ap.add_argument("--data")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    data = data_dir(a.data)
    label_dir = data / "rgbt-tiny" / "fusion_v1" / "labels"
    sess_of, frames, boxes = load_tables(data)
    out_dir = ROOT / "runs" / "_cv" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for tag in a.tags:
        for seed in a.seeds:
            runs = [f"{a.prefix}_{tag}_f{k}_e{a.epochs}_s{seed}" for k in range(a.folds)]
            if not all((ROOT / "runs" / r / "weights" / "last.pt").exists() for r in runs):
                print(f"skip {tag} seed {seed}: not all folds are finished")
                continue
            parts = [score_fold(r, fold_val(tag, k), sess_of, frames, boxes, a.thr, not a.no_predict, data, a.device)
                     for k, r in enumerate(runs)]
            p, gt, fr = pooled(parts, a.thr)
            t, fa = session_table(p, gt, fr, a.thr, label_dir)
            s = summary(t, a.flag)
            s["ci"] = boot(t, a.flag, a.boot)
            s["ap"] = ev.average_precision(p["conf"], p["tp"], len(gt))[0]
            for b in BUDGETS:
                s[f"rec@{b}"], s[f"thr@{b}"] = at_budget(p, gt, fr, b)
            for b in BUDGETS:
                s[f"recf@{b}"], s[f"faf@{b}"] = at_budget_folds(parts, b)
            s["folds"] = [summary(session_table(*[x[i] for i in range(3)], a.thr, label_dir)[0], a.flag)["recall"] for x in parts]
            results[(tag, seed)] = (s, t)
            print(f"{tag} seed {seed}: recall {s['recall']:.3f}, fa/free frame {s['fa_free']:.3f}, F1 {s['f1']:.3f}", flush=True)
    if not results:
        raise SystemExit("nothing to report")

    f3 = lambda v: f"{v:.3f}"
    ci = lambda x: f"{x[0]:.2f} to {x[1]:.2f}"
    L = [f"# Cross-validation, out-of-fold  |  threshold {a.thr}  |  doubtful sessions {', '.join(a.flag) or 'none'}", "",
         "Drone recall on the drone sessions (IR labels), false alarms per frame of the drone-free sessions, every session judged once by a "
         "fold model that did not train on it. Intervals resample sessions (see the script header), so they are wide.", "",
         "## Per run", "",
         "| tag | seed | recall (lenient) | recall 95% | recall strict | recall without flagged | FA / drone-free frame | FA 95% | FA / drone-session frame | precision | F1 | AP (pooled) | recall @ 0.01 FA/frame | recall @ 0.05 FA/frame | recall @ 0.01, own threshold per fold (FA reached) | recall @ 0.05, own threshold per fold (FA reached) | recall per fold |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (tag, seed), (s, t) in results.items():
        L.append(f"| {tag} | {seed} | {f3(s['recall'])} | {ci(s['ci']['recall'])} | {f3(s['recall_strict'])} | {f3(s['recall_ok'])} | {f3(s['fa_free'])} | "
                 f"{ci(s['ci']['fa_free'])} | {f3(s['fa_drone'])} | {f3(s['precision'])} | {f3(s['f1'])} | {f3(s['ap'])} | "
                 f"{f3(s['rec@0.01'])} | {f3(s['rec@0.05'])} | {f3(s['recf@0.01'])} ({f3(s['faf@0.01'])}) | {f3(s['recf@0.05'])} ({f3(s['faf@0.05'])}) | {' / '.join(f'{v:.2f}' for v in s['folds'])} |")
    tags = sorted({k[0] for k in results}, key=a.tags.index)
    if any(sum(1 for k in results if k[0] == tg) > 1 for tg in tags):
        L += ["", "## Mean and spread over seeds (spread = standard deviation of the seeds)", "",
              "| tag | seeds | recall | recall without flagged | FA / drone-free frame | F1 | recall @ 0.01 FA/frame |", "|---|---|---|---|---|---|---|"]
        for tg in tags:
            ss = [v[0] for k, v in results.items() if k[0] == tg]
            m = lambda key: f"{np.mean([x[key] for x in ss]):.3f} +- {np.std([x[key] for x in ss], ddof=1) if len(ss) > 1 else float('nan'):.3f}"
            L.append(f"| {tg} | {len(ss)} | {m('recall')} | {m('recall_ok')} | {m('fa_free')} | {m('f1')} | {m('rec@0.01')} |")
    drone_s = sorted({s for _, (_, t) in results.items() for s in t[t["n_gt"] > 0]["session"]})
    L += ["", "## Drone recall per session (mean over seeds)", "", "| session | drone boxes | " + " | ".join(tags) + " |",
          "|---|---|" + "---|" * len(tags)]
    for sname in drone_s:
        cells = []
        n_gt = 0
        for tg in tags:
            vals = []
            for (tag, seed), (s, t) in results.items():
                if tag == tg:
                    r = t[t["session"] == sname].iloc[0]
                    vals.append(r["hit"] / max(r["n_gt"], 1))
                    n_gt = int(r["n_gt"])
            cells.append(f"{np.mean(vals):.2f}")
        L.append(f"| {sname}{' (flagged)' if sname in a.flag else ''} | {n_gt} | " + " | ".join(cells) + " |")
    L += ["", "## False alarms by what they sit on (all sessions, mean over seeds)", "",
          "| tag | " + " | ".join(["background", "plane", "ship", "pedestrian", "car", "cyclist", "bus", "drone (extra box)"]) + " |", "|---|" + "---|" * 8]
    for tg in tags:
        ts = [t for (tag, _), (_, t) in results.items() if tag == tg]
        cells = [f"{np.mean([t.get('fa_' + c, pd.Series([0])).sum() for t in ts]):.0f}" for c in ["background", "plane", "ship", "pedestrian", "car", "cyclist", "bus", "drone"]]
        L.append(f"| {tg} | " + " | ".join(cells) + " |")
    worst = pd.concat([t.assign(tag=tag, seed=seed) for (tag, seed), (_, t) in results.items()])
    worst = worst[worst["n_gt"] == 0].assign(rate=lambda d: d["fa"] / d["frames"]).groupby("session").agg(frames=("frames", "first"), fa_per_frame=("rate", "mean")).sort_values("fa_per_frame", ascending=False).head(6)
    L += ["", "## Drone-free sessions with the most false alarms (mean over runs)", "", "| session | frames | FA / frame |", "|---|---|---|"]
    L += [f"| {i} | {r['frames']} | {r['fa_per_frame']:.3f} |" for i, r in worst.iterrows()]
    L += ["", "Per-session counts of every run: per_session.csv. Recall counts a drone box as found if a drone prediction with confidence >= the threshold "
          "matches it (lenient). False alarms are unmatched drone predictions at that confidence."]
    (out_dir / "report.md").write_text("\n".join(L) + "\n")
    pd.concat([t.assign(tag=tag, seed=seed) for (tag, seed), (_, t) in results.items()]).to_csv(out_dir / "per_session.csv", index=False)
    print(f"\nwrote {out_dir / 'report.md'}")


if __name__ == "__main__":
    sys.exit(main())
