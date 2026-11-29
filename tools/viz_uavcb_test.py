"""Figures of the UAV-CB test results: (1) metric bars of the three models, (2) test pictures with the ground truth and the predictions.

    export EMBML_DATA=<your data folder>   # holds uav-cb/
    python tools/viz_uavcb_test.py            # reads <data>/uav-cb/eval_test.log (made by tools/eval_coco.py) and runs the three models on test

Writes <data>/uav-cb/results/uavcb_test_metrics.png and uavcb_test_examples.png.
Colours: the first three slots of the reference palette (blue, orange, aqua), validated for all pairs; the contrast of orange and aqua on white
is below 3:1, so every bar has its value written on it and every model is named in a legend (not colour alone).
"""

import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

from common import data_dir

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 512
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = [("ir_uavcb_e30_s0", "ir", "IR only", "#257de0"), ("rgb_own_uavcb_e30_s0", "rgb_own", "RGB only", "#f47230"), ("fusion_uavcb_e30_s0", "fusion", "RGB + IR fusion", "#00b894")]


def read_table(log):
    rows = {}
    for line in Path(log).read_text().splitlines():
        m = re.match(r"^(\w+_uavcb_e30_s0)\s+(.*)$", line.strip())
        if m and len(m.group(2).split()) >= 11:
            rows[m.group(1)] = [float(v) for v in m.group(2).split()]
    return rows


def fig_metrics(tab, out):
    metrics = [("AP (IoU 0.5 to 0.95)", 0), ("AP50", 1), ("AP75", 2), ("Recall at 0.05 false alarms per picture", 6)]
    fig, axs = plt.subplots(1, 4, figsize=(13, 4.2), facecolor="white")
    for ax, (name, i) in zip(axs, metrics):
        vals = [tab[r][i] for r, _, _, _ in MODELS]
        xs = np.arange(3)
        bars = ax.bar(xs, vals, width=0.55, color=[c for *_, c in MODELS], zorder=3)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=10, color=INK)
        ax.set_ylim(0, 1.05); ax.set_xticks([])
        ax.set_title(name, fontsize=10.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb"); ax.tick_params(axis="y", colors=INK2, length=0, labelsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for *_, c in MODELS]
    fig.legend(handles, [n for _, _, n, _ in MODELS], loc="upper center", ncol=3, frameon=False, fontsize=10.5, labelcolor=INK, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.02, "UAV-CB official test split (682 pictures), pycocotools, best.pt, seed 0 (one seed: differences under about 2 AP points are not results). "
             "IR and fusion are scored on the thermal boxes, RGB only on the RGB boxes.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94)); fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)


def iou_xywh(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def gt_of(base, sset, name):
    xc, yc, w, h = (float(v) for v in (base / sset / "labels" / "test" / f"{name}.txt").read_text().split()[1:5])
    return [(xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H]


def fig_examples(base, out):
    names = [Path(l).stem for l in (base / "fusion" / "test.txt").read_text().split()]
    res = {}
    for run, sset, _, _ in MODELS:
        model = YOLO(ROOT / "runs" / run / "weights" / "best.pt")
        res[run] = {}
        for n in names:
            img = cv2.imread(str(base / sset / "images" / "test" / f"{n}.png"), cv2.IMREAD_UNCHANGED)
            r = model.predict(img, imgsz=640, conf=0.05, iou=0.6, max_det=20, verbose=False, device="0")[0]
            b = r.boxes
            res[run][n] = [(float(s), [x1, y1, x2 - x1, y2 - y1]) for s, (x1, y1, x2, y2) in zip(b.conf.tolist(), b.xyxy.tolist())]
    def hit(run, sset, n, thr=0.25):
        g = gt_of(base, sset, n)
        return any(s >= thr and iou_xywh(bb, g) >= 0.5 for s, bb in res[run][n])
    rng = np.random.default_rng(3)
    both = [n for n in names if all(hit(r, s, n) for r, s, _, _ in MODELS)]
    fus_miss = [n for n in names if hit("ir_uavcb_e30_s0", "ir", n) and not hit("fusion_uavcb_e30_s0", "fusion", n)]
    all_miss = [n for n in names if not any(hit(r, s, n) for r, s, _, _ in MODELS)]
    print(f"test pictures: all three find the drone {len(both)}, fusion misses but IR finds {len(fus_miss)}, nobody finds {len(all_miss)}")
    pick = [("all three find it", n) for n in rng.choice(both, 2, replace=False)] + [("IR finds it, fusion misses", n) for n in rng.choice(fus_miss, 2, replace=False)] \
        + ([("nobody finds it", n) for n in rng.choice(all_miss, 1, replace=False)] if all_miss else [])
    R = 56
    rows = []
    for why, n in pick:
        g_ir = gt_of(base, "fusion", n)
        cx, cy = g_ir[0] + g_ir[2] / 2, g_ir[1] + g_ir[3] / 2
        x0 = int(min(max(cx - R, 0), W - 2 * R)); y0 = int(min(max(cy - R, 0), H - 2 * R))
        tiles = []
        for run, sset, mname, col in MODELS:
            im = cv2.imread(str(base / sset / "images" / "test" / f"{n}.png"), cv2.IMREAD_UNCHANGED)
            show = cv2.cvtColor(im[:, :, 3], cv2.COLOR_GRAY2BGR) if sset == "fusion" else im.copy()    # fusion: show its IR channel; ir and rgb_own are 3-channel files
            t = cv2.resize(show[y0:y0 + 2 * R, x0:x0 + 2 * R], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            g = gt_of(base, sset, n)
            cv2.rectangle(t, (int((g[0] - x0) * 3), int((g[1] - y0) * 3)), (int((g[0] + g[2] - x0) * 3), int((g[1] + g[3] - y0) * 3)), (0, 220, 0), 1)       # green = label
            for s, bb in sorted(res[run][n], key=lambda z: -z[0])[:2]:
                if s < 0.25:
                    continue
                cv2.rectangle(t, (int((bb[0] - x0) * 3), int((bb[1] - y0) * 3)), (int((bb[0] + bb[2] - x0) * 3), int((bb[1] + bb[3] - y0) * 3)), (0, 0, 255), 1)  # red = prediction
                cv2.putText(t, f"{s:.2f}", (int((bb[0] - x0) * 3), max(int((bb[1] - y0) * 3) - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            cap = np.full((22, t.shape[1], 3), 255, np.uint8)
            cv2.putText(cap, mname, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1)
            tiles.append(np.vstack([cap, t]))
        cap2 = np.full((20, sum(t.shape[1] for t in tiles) + 8, 3), 255, np.uint8)
        cv2.putText(cap2, f"{n}   [{why}]   green = label, red = prediction with confidence (shown if >= 0.25)", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1)
        sep = np.full((tiles[0].shape[0], 4, 3), 255, np.uint8)
        rows.append(np.vstack([cap2, np.hstack([tiles[0], sep, tiles[1], sep, tiles[2]])]))
    cv2.imwrite(str(out), np.vstack(rows))


def main():
    base = data_dir(None) / "uav-cb"
    out = base / "results"
    out.mkdir(exist_ok=True)
    tab = read_table(base / "eval_test.log")
    fig_metrics(tab, out / "uavcb_test_metrics.png")
    fig_examples(base, out / "uavcb_test_examples.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
