"""Recall at the val-chosen threshold (best F1 on val, applied to test) for the trainings table. python tools/recall_table.py"""
import json
import numpy as np
from early_vs_ir_report import predict, counts, GRID, W, H
from common import data_dir
from pathlib import Path

def gt(base, sset, split, n):
    xc, yc, w, h = (float(v) for v in (base / sset / "labels" / split / f"{n}.txt").read_text().split()[1:5])
    return [(xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H]

GROUPS = {
 "ir_sgd": ("ir", [f"ir_uavcb_sgd_e60_s{k}" for k in range(3)]),
 "early_sgd": ("fusion", [f"fusion_uavcb_sgd_sh24_e60_s{k}" for k in range(3)]),
 "early_drop": ("fusion", [f"fusion_uavcb_sgd_sh24_drop03_e60_s{k}" for k in range(3)]),   # the main model
 "ir_cont": ("ir", ["ir_cont_uavcb_sgd_e60_s0"]),
 "ir_s": ("ir", [f"ir_s_uavcb_sgd_e60_s{k}" for k in range(2)]),
 "early_s": ("fusion", [f"fusion_s_uavcb_sgd_sh24_e60_s{k}" for k in range(2)]),
}
base = data_dir(None) / "uav-cb"
out = {}
for g, (sset, runs) in GROUPS.items():
    if not all((Path(__file__).resolve().parents[1] / "runs" / r).is_dir() for r in runs):
        print(g, "skipped: run folders not in runs/"); continue
    rec, thr = [], []
    for run in runs:
        vn, vp = predict(run, sset, "val", base); vg = {n: gt(base, sset, "val", n) for n in vn}
        f1 = [2 * c[0] / (2 * c[0] + c[1] + c[2]) for c in (counts(vn, vp, vg, t) for t in GRID)]
        t = float(GRID[int(np.argmax(f1))]); thr.append(t)
        tn, tp_ = predict(run, sset, "test", base); tg = {n: gt(base, sset, "test", n) for n in tn}
        c = counts(tn, tp_, tg, t); rec.append(c[0] / len(tn))
    out[g] = dict(recall=float(np.mean(rec)), per=rec, thr=thr)
    print(g, round(out[g]["recall"], 3), [round(r, 3) for r in rec], thr, flush=True)
(base / "results" / "recall_table.json").write_text(json.dumps(out))
