"""Per-session precision-recall analysis of cross-validation runs (one fold model per session it did not train on).

    python tools/session_curves.py --tag cv1 --seed 0 --thr 0.05 --name cv1_session_pr

For each drone session (S018, S026, S024, S022, S021, S005) the prediction file of the fold model that had it in validation
(runs/fusion_<tag>_f<k>_e30_s<seed>/preds_val_last.csv, confidence >= 0.001) is cut to the session's clips and to every fourth
frame (frame % 4 == 0, as in the channel and training-fit checks), and matched to the drone boxes (IR labels of
metadata/boxes_drone.csv) with the matching of tools/evaluate.py (IoU >= 0.5 or centres within 4 px). No model is retrained or run.

Question it answers: is the low recall caused by the confidence threshold (the drone boxes exist, but with confidence under 0.05),
or does the model not tell drones from false alarms in an unseen session (no box at all, or the same confidence as the false alarms)?

Output in runs/_cv/<name>/: pr_per_session.png, recall_vs_threshold.png, precision_vs_threshold.png, conf_separation.png,
summary.csv. summary.csv columns: session, fold, light, frames, n_gt, AP, precision, recall, TP, FP, FN at --thr; then
  recall_0.001      recall if the threshold is lowered to 0.001 (the lowest the files hold)
  found / weak / none   share of drone boxes with a matching box of confidence >= thr / only below thr / no matching box at all
  conf_gt_median    median confidence of the best matching box (drone boxes that have one)
  conf_fp_median    median confidence of the unmatched drone predictions (false alarms) of the session
  auc_tp_vs_fp      probability that a matched box has a higher confidence than a false alarm (0.5 = the confidence says nothing)
  best_thr, best_f1, f1_at_thr   threshold with the best F1 inside this session, and F1 there and at --thr
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as ev
import eval_plots as P
from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
FOLD_OF = {"S026": 0, "S022": 0, "S018": 1, "S024": 1, "S021": 2, "S005": 2}
ORDER = ["S018", "S026", "S024", "S022", "S021", "S005"]


def auc(pos, neg):
    """P(pos > neg), ties count half."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="cv1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--name", default="cv1_session_pr")
    ap.add_argument("--step", type=int, default=4, help="keep frames with frame %% step == 0")
    a = ap.parse_args()
    out = ROOT / "runs" / "_cv" / a.name
    out.mkdir(parents=True, exist_ok=True)

    clips = pd.read_csv(ev.META / "clips.csv")[["clip", "session"]]
    boxes = pd.read_csv(ev.META / "boxes_drone.csv")
    boxes = boxes[(boxes["dataset"] == "rgbt") & (boxes["modality"] == "ir")].merge(clips, on="clip")
    boxes["cls"] = 5
    light = pd.read_csv(ev.META / "sessions.csv").set_index("session")["light"]
    grid = np.geomspace(0.001, 0.9, 120)
    res = {}
    rows = []
    for s in ORDER:
        k = FOLD_OF[s]
        p = pd.read_csv(ROOT / "runs" / f"fusion_{a.tag}_f{k}_e{a.epochs}_s{a.seed}" / "preds_val_last.csv")
        sc = set(clips[clips["session"] == s]["clip"])
        p = p[(p["cls"] == 5) & p["clip"].isin(sc) & (p["frame"] % a.step == 0)].reset_index(drop=True)
        g = boxes[(boxes["session"] == s) & (boxes["frame"] % a.step == 0)].reset_index(drop=True)
        n_frames = int(pd.read_csv(ev.META / "frames.csv").query("clip in @sc and frame % @a.step == 0").shape[0])
        tp, gconf = ev.match_once(p, g[["clip", "frame", "cls", "x1", "y1", "x2", "y2"]], 5, True)
        p["tp"] = tp.to_numpy()
        g["conf"] = gconf.to_numpy()
        n_gt = len(g)
        rec = np.array([(g["conf"] >= t).sum() / n_gt for t in grid])
        tpn = np.array([((p["conf"] >= t) & p["tp"]).sum() for t in grid])
        fpn = np.array([((p["conf"] >= t) & ~p["tp"]).sum() for t in grid])
        prec = np.where(tpn + fpn > 0, tpn / np.maximum(tpn + fpn, 1), np.nan)
        f1 = np.where((prec + rec) > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0)
        f1 = np.nan_to_num(f1)
        ap_s, r_c, p_c = ev.average_precision(p["conf"], p["tp"], n_gt)
        at = a.thr
        hit = int((g["conf"] >= at).sum())
        tp_n = int(((p["conf"] >= at) & p["tp"]).sum())
        fp_n = int(((p["conf"] >= at) & ~p["tp"]).sum())
        matched = g["conf"].dropna()
        weak = int(((g["conf"] < at)).sum())
        none = int(g["conf"].isna().sum())
        fp_conf = p[~p["tp"]]["conf"].to_numpy()
        ia = int(np.argmax(f1))
        pr_at = tp_n / max(tp_n + fp_n, 1)
        rc_at = hit / n_gt
        rows.append(dict(session=s, fold=k, light=light[s], frames=n_frames, n_gt=n_gt, AP=round(ap_s, 4),
                         precision=round(pr_at, 4), recall=round(rc_at, 4), TP=tp_n, FP=fp_n, FN=n_gt - hit,
                         recall_0001=round(float((g["conf"] >= 0.001).sum() / n_gt), 4),
                         found=round(hit / n_gt, 3), weak=round(weak / n_gt, 3), none=round(none / n_gt, 3),
                         conf_gt_median=round(float(matched.median()), 4) if len(matched) else np.nan,
                         conf_fp_median=round(float(np.median(fp_conf)), 4) if len(fp_conf) else np.nan,
                         auc_tp_vs_fp=round(auc(p[p["tp"]]["conf"].to_numpy(), fp_conf), 3),
                         best_thr=round(float(grid[ia]), 4), best_f1=round(float(f1[ia]), 3),
                         f1_at_thr=round(2 * pr_at * rc_at / max(pr_at + rc_at, 1e-9), 3)))
        res[s] = dict(rec=rec, prec=prec, r_c=r_c, p_c=p_c, ap=ap_s, gconf=g["conf"].to_numpy(), fp=fp_conf, tpconf=p[p["tp"]]["conf"].to_numpy())
    df = pd.DataFrame(rows).rename(columns={"recall_0001": "recall_0.001"})
    df.to_csv(out / "summary.csv", index=False)

    P.style()
    import matplotlib.pyplot as plt
    col = {s: P.SERIES[i] for i, s in enumerate(ORDER)}

    fig, ax = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True, sharey=True)
    for a_, s in zip(ax.ravel(), ORDER):
        r = res[s]
        P.clean(a_, "both")
        rr = np.concatenate([[0], r["r_c"]]); pp = np.concatenate([[r["p_c"][0] if len(r["p_c"]) else 1], r["p_c"]])
        a_.plot(rr, pp, color=col[s], lw=2)
        i = int(np.argmin(np.abs(grid - a.thr)))
        if np.isfinite(r["prec"][i]):
            a_.plot(r["rec"][i], r["prec"][i], "o", color=col[s], ms=8, mec=P.BG, mew=1.5)
        row = df[df["session"] == s].iloc[0]
        a_.set_title(f"{s} ({row['light']}, fold f{row['fold']})  AP {row['AP']:.3f}", loc="left", fontsize=10)
        a_.text(0.98, 0.97, f"at {a.thr}: recall {row['recall']:.2f}, precision {row['precision']:.2f}\nrecall at 0.001: {row['recall_0.001']:.2f}",
                transform=a_.transAxes, ha="right", va="top", fontsize=8.5, color=P.INK2)
        a_.set_xlim(0, 1); a_.set_ylim(0, 1.02)
    for a_ in ax[1]:
        a_.set_xlabel("recall")
    for a_ in ax[:, 0]:
        a_.set_ylabel("precision")
    fig.suptitle(f"Precision-recall per validation session ({a.tag}, seed {a.seed}, every {a.step}th frame; dot = threshold {a.thr})",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "pr_per_session.png", dpi=120, facecolor=P.BG); plt.close(fig)

    for key, fname, ylabel in (("rec", "recall_vs_threshold.png", "recall"), ("prec", "precision_vs_threshold.png", "precision")):
        fig, ax1 = plt.subplots(figsize=(9, 5.2))
        P.clean(ax1, "both")
        for s in ORDER:
            ax1.plot(grid, res[s][key], color=col[s], lw=2, label=s)
            y = res[s][key][int(np.argmin(np.abs(grid - a.thr)))]
            if np.isfinite(y):
                ax1.text(grid[0] * 0.93, res[s][key][0], s, color=P.INK2, fontsize=8, ha="right", va="center")
        ax1.axvline(a.thr, color=P.INK2, ls="--", lw=1)
        ax1.text(a.thr * 1.05, 1.0, f"threshold {a.thr}", fontsize=8.5, color=P.INK2, va="top")
        ax1.set_xscale("log"); ax1.set_ylim(0, 1.02); ax1.set_xlim(0.0005, 0.9)
        ax1.set_xlabel("confidence threshold"); ax1.set_ylabel(ylabel)
        ax1.set_title(f"{ylabel.capitalize()} against threshold, per validation session ({a.tag}, seed {a.seed})", loc="left", fontsize=10.5)
        ax1.legend(frameon=False, fontsize=9, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        fig.tight_layout(); fig.savefig(out / fname, dpi=120, facecolor=P.BG); plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True)
    bins = np.geomspace(0.001, 1.0, 40)
    for a_, s in zip(ax.ravel(), ORDER):
        r = res[s]
        P.clean(a_, "y")
        a_.hist(np.clip(r["fp"], 0.001, 1), bins=bins, color=P.ORANGE, alpha=0.75, label="false alarms")
        a_.hist(np.clip(r["tpconf"], 0.001, 1), bins=bins, color=P.BLUE, alpha=0.85, label="boxes matched to a drone")
        a_.axvline(a.thr, color=P.INK2, ls="--", lw=1)
        a_.set_xscale("log")
        row = df[df["session"] == s].iloc[0]
        a_.set_title(f"{s}: found {row['found']:.0%}, weak {row['weak']:.0%}, no box {row['none']:.0%}", loc="left", fontsize=10)
        a_.text(0.98, 0.95, f"AUC match vs false alarm {row['auc_tp_vs_fp']}", transform=a_.transAxes, ha="right", va="top", fontsize=8.5, color=P.INK2)
    ax[0, 0].legend(frameon=False, fontsize=8.5, loc="upper left")
    for a_ in ax[1]:
        a_.set_xlabel("confidence")
    for a_ in ax[:, 0]:
        a_.set_ylabel("predicted boxes")
    fig.suptitle("Do the confidences separate drones from false alarms? (dashed = threshold)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "conf_separation.png", dpi=120, facecolor=P.BG); plt.close(fig)
    print(df.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
