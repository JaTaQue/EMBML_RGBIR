"""PR curve and counts of IR only vs the main model (early fusion + RGB dropout) on the VAL set (3 seeds). Writes <data>/uav-cb/results/pr_val.json"""
import json
import numpy as np
from early_vs_ir_report import predict, counts, GRID, CURVE, EARLY_RUN, gt
from common import data_dir
base = data_dir(None) / "uav-cb"
res = {}
for key, tmpl, sset in (("ir", "ir_uavcb_sgd_e60_s{}", "ir"), ("early", EARLY_RUN, "fusion")):
    curves, tots, thrs = [], [], []
    for k in range(3):
        vn, vp = predict(tmpl.format(k), sset, "val", base); vg = {n: gt(base, "val", n) for n in vn}
        f1 = [2 * c[0] / (2 * c[0] + c[1] + c[2]) for c in (counts(vn, vp, vg, t) for t in GRID)]
        thr = float(GRID[int(np.argmax(f1))]); thrs.append(thr); tots.append(counts(vn, vp, vg, thr))
        curves.append([(lambda c: (c[0] / (c[0] + c[1]) if c[0] + c[1] else 1.0, c[0] / len(vn)))(counts(vn, vp, vg, t)) for t in CURVE])
        print(key, k, thr, tots[-1], len(vn), flush=True)
    res[key] = dict(curve=np.mean(curves, 0).tolist(), tp_fp_fn=tots, thr=thrs, n=len(vn))
(base / "results" / "pr_val.json").write_text(json.dumps(res))
