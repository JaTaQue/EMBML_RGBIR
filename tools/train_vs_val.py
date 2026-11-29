"""Train versus validation detection metrics of cross-validation runs, as tables for sharing (English markdown + csv).

    python tools/train_vs_val.py --tag cv1 --seed 0 --thr 0.05 --name cv1_baseline

Every fold model is judged twice with the same rules (tools/evaluate.py matching: IoU >= 0.5 or centres within 4 px; drone boxes are the IR labels
of metadata/boxes_drone.csv; every 4th frame; all frames of the clips of the drone sessions, so a prediction in a frame without a drone is a false alarm):
  seen    the drone sessions the model was trained on (its train split)
  unseen  the drone sessions of its validation split (never trained on, every session is unseen in exactly one fold)
The prediction file of the validation sessions is runs/<run>/preds_val_last.csv; the predictions on the seen sessions are made here and cached in
runs/<run>/preds_seen_last.csv (this is the only step that runs a model). Output in runs/_cv/<name>/: share_tables.md, train_vs_val_by_fold.csv,
train_vs_val_by_size.csv, train_vs_val_by_session.csv. Drone-free sessions are not in these tables (see tools/evaluate_cv.py for false alarms there).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import evaluate as ev
from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
DRONE_SESSIONS = ["S026", "S018", "S024", "S005", "S021", "S022"]
EDGES = [0, 6, 8, 12, 1e9]
NAMES = ["<6 px", "6-8 px", "8-12 px", "12+ px"]


def seen_preds(run, frames, data, device):
    path = ROOT / "runs" / run / "preds_seen_last.csv"
    if path.exists():
        return pd.read_csv(path)
    from ultralytics import YOLO
    m = YOLO(ROOT / "runs" / run / "weights" / "last.pt")
    root = data / "rgbt-tiny" / "fusion_v1" / "images"
    rows = []
    for clip, fr in frames[["clip", "frame"]].itertuples(index=False):
        img = cv2.imread(str(root / clip / f"{fr:05d}.png"), cv2.IMREAD_UNCHANGED)
        r = m.predict(img, imgsz=640, conf=0.001, iou=0.6, max_det=300, verbose=False, device=device)[0]
        for c, s, xy in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            rows.append((clip, fr, int(c), round(s, 4), *[round(v, 1) for v in xy]))
    df = pd.DataFrame(rows, columns=["clip", "frame", "cls", "conf", "x1", "y1", "x2", "y2"])
    df.to_csv(path, index=False)
    return df


def score(p, gt, thr):
    """(gt table with hit, prediction table with tp and size) for one model on one set of frames."""
    p = p[(p["cls"] == 5)].reset_index(drop=True)
    tp, gconf = ev.match_once(p, gt[["clip", "frame", "cls", "x1", "y1", "x2", "y2"]], 5, True)
    p["tp"] = tp.to_numpy()
    p["size"] = np.sqrt((p["x2"] - p["x1"]) * (p["y2"] - p["y1"]))
    g = gt.copy()
    g["hit"] = (gconf.to_numpy() >= thr)
    return g, p[p["conf"] >= thr].copy()


def prf(tp, fp, fn):
    r = tp / max(tp + fn, 1)
    pr = tp / max(tp + fp, 1)
    return r, pr, 2 * r * pr / max(r + pr, 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="cv1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--name", default="cv1_baseline")
    ap.add_argument("--device", default="0")
    ap.add_argument("--data")
    a = ap.parse_args()
    data = data_dir(a.data)
    out = ROOT / "runs" / "_cv" / a.name
    out.mkdir(parents=True, exist_ok=True)

    clips = pd.read_csv(ev.META / "clips.csv")[["clip", "session"]]
    sess_of = dict(zip(clips["clip"], clips["session"]))
    frames = pd.read_csv(ev.META / "frames.csv")
    boxes = pd.read_csv(ev.META / "boxes_drone.csv")
    boxes = boxes[(boxes["dataset"] == "rgbt") & (boxes["modality"] == "ir")].copy()
    boxes["cls"] = 5

    parts = {"seen": [], "unseen": []}   # (fold, gt, preds)
    for k in range(3):
        run = f"fusion_{a.tag}_f{k}_e{a.epochs}_s{a.seed}"
        asg = pd.read_csv(ROOT / "splits" / f"{a.tag}_f{k}" / "assignment.csv")
        asg = asg[asg["dataset"] == "rgbt"]
        for kind, split in (("seen", "train"), ("unseen", "val")):
            cl = set(asg[asg["split"] == split]["clip"]) & {c for c, s in sess_of.items() if s in DRONE_SESSIONS}
            fr = frames[frames["clip"].isin(cl) & (frames["frame"] % a.step == 0)]
            gt = boxes[boxes["clip"].isin(cl) & (boxes["frame"] % a.step == 0)].reset_index(drop=True)
            if kind == "seen":
                p = seen_preds(run, fr, data, a.device)
            else:
                p = pd.read_csv(ROOT / "runs" / run / "preds_val_last.csv")
            p = p[p["clip"].isin(cl) & (p["frame"] % a.step == 0)]
            g, pk = score(p, gt, a.thr)
            g["session"] = g["clip"].map(sess_of)
            pk["session"] = pk["clip"].map(sess_of)
            parts[kind].append((k, g, pk, len(fr)))
            print(f"fold {k} {kind}: {len(gt)} drone boxes, {len(fr)} frames", flush=True)

    # by fold
    rows = []
    for kind in ("seen", "unseen"):
        tot = [0, 0, 0]
        for k, g, pk, nfr in parts[kind]:
            tp, fp, fn = int(g["hit"].sum()), int((~pk["tp"]).sum()), int((~g["hit"]).sum())
            r, pr, f1 = prf(tp, fp, fn)
            rows.append(dict(fold=f"f{k}", data=kind, sessions=", ".join(sorted(g["session"].unique())), frames=nfr, drone_boxes=len(g),
                             recall=r, precision=pr, F1=f1, TP=tp, FP=fp, FN=fn))
            tot = [tot[0] + tp, tot[1] + fp, tot[2] + fn]
        r, pr, f1 = prf(*tot)
        rows.append(dict(fold="all folds", data=kind, sessions="", frames=sum(x[3] for x in parts[kind]), drone_boxes=tot[0] + tot[2],
                         recall=r, precision=pr, F1=f1, TP=tot[0], FP=tot[1], FN=tot[2]))
    by_fold = pd.DataFrame(rows)
    by_fold.to_csv(out / "train_vs_val_by_fold.csv", index=False)

    # by size
    rows = []
    for kind in ("seen", "unseen"):
        G = pd.concat([x[1] for x in parts[kind]])
        Pk = pd.concat([x[2] for x in parts[kind]])
        G["bin"] = pd.cut(G["size_px"], EDGES, labels=NAMES, right=False)
        Pk["bin"] = pd.cut(Pk["size"], EDGES, labels=NAMES, right=False)
        for n in NAMES:
            g = G[G["bin"] == n]
            pk = Pk[Pk["bin"] == n]
            rows.append(dict(data=kind, size=n, drone_boxes=len(g), recall=g["hit"].mean() if len(g) else np.nan,
                             predicted_boxes=len(pk), precision=pk["tp"].mean() if len(pk) else np.nan, TP=int(pk["tp"].sum()), FP=int((~pk["tp"]).sum())))
    by_size = pd.DataFrame(rows)
    by_size.to_csv(out / "train_vs_val_by_size.csv", index=False)

    # by session
    rows = []
    for s in DRONE_SESSIONS:
        row = dict(session=s)
        for kind in ("seen", "unseen"):
            hits = [(int(g[g["session"] == s]["hit"].sum()), int((g["session"] == s).sum())) for _, g, _, _ in parts[kind] if (g["session"] == s).any()]
            row[kind + "_boxes"] = sum(h[1] for h in hits) // max(len(hits), 1)
            row[kind + "_recall"] = np.mean([h[0] / h[1] for h in hits]) if hits else np.nan
        rows.append(row)
    by_sess = pd.DataFrame(rows)
    sz = boxes[boxes["session" if "session" in boxes else "clip"].notna()] if False else None
    by_sess.to_csv(out / "train_vs_val_by_session.csv", index=False)

    f = lambda v: "-" if pd.isna(v) else f"{v:.2f}"
    L = [f"# Seen versus unseen sessions: {a.tag} baseline (seed {a.seed}), threshold {a.thr}", "",
         "Fusion YOLO26n (RGB + IR, 4 channels), RGBT-Tiny only, 3 cross-validation folds split by recording session. Each fold model is scored on the "
         "drone sessions it **trained on (seen)** and on the 2 drone sessions it **never saw (unseen)**, with identical matching rules (IoU >= 0.5 or box "
         f"centres within 4 px). Every 4th frame, drone sessions only. Drone boxes are the IR labels.", "",
         "## 1. Seen versus unseen, by fold", "", "| Fold | Data | Sessions | Drone boxes | Recall | Precision | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in by_fold.itertuples():
        L.append(f"| {r.fold} | {r.data} | {r.sessions} | {r.drone_boxes} | {f(r.recall)} | {f(r.precision)} | {f(r.F1)} | {r.TP} | {r.FP} | {r.FN} |")
    L += ["", "## 2. By drone size (pooled over the folds)", "",
          "Size = square root of the box area in pixels (the image is 640 x 512). Recall is counted by the size of the labelled drone, precision by the size of the predicted box.", "",
          "| Drone size | Seen: boxes | Seen: recall | Seen: precision | Unseen: boxes | Unseen: recall | Unseen: precision |", "|---|---|---|---|---|---|---|"]
    for n in NAMES:
        s = by_size[(by_size["data"] == "seen") & (by_size["size"] == n)].iloc[0]
        u = by_size[(by_size["data"] == "unseen") & (by_size["size"] == n)].iloc[0]
        L.append(f"| {n} | {s.drone_boxes} | {f(s.recall)} | {f(s.precision)} | {u.drone_boxes} | {f(u.recall)} | {f(u.precision)} |")
    L += ["", "## 3. By session", "", "| Session | Seen: recall (mean over the folds it was trained in) | Unseen: recall (its validation fold) | Drone boxes |", "|---|---|---|---|"]
    for r in by_sess.itertuples():
        L.append(f"| {r.session} | {f(r.seen_recall)} | {f(r.unseen_recall)} | {r.unseen_boxes} |")
    L += ["", "Notes: one seed, 6 drone sessions, so the numbers carry a wide uncertainty (about +-0.1 F1 between seeds of the same recipe). Precision here counts "
          "false alarms in the frames of the drone sessions only; false alarms on drone-free sessions are higher (see the cross-validation report)."]
    (out / "share_tables.md").write_text("\n".join(L) + "\n")
    print((out / "share_tables.md").read_text())


if __name__ == "__main__":
    main()
