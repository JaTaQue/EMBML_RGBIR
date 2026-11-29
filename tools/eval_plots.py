"""Figures for tools/evaluate.py. Each function takes plain arrays/tables and a file name."""

from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
BLUE, ORANGE, YELLOW, GREY = "#2a78d6", "#eb6834", "#eda100", "#b9b8b2"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]


def style():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": BG})


def clean(ax, grid="y"):
    ax.set_facecolor(BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def confusion(M, names, title, path):
    """M: (K+1, K+1) counts, rows true, columns predicted, last = background. Row and column normalised."""
    style()
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.4))
    lab = names + ["background"]
    for a, axis, sub in ((ax[0], 1, "share of each TRUE class (row): what the model did with it"),
                         (ax[1], 0, "share of each PREDICTED class (column): what was really there")):
        tot = M.sum(axis=axis, keepdims=True)
        P = np.divide(M, tot, out=np.zeros(M.shape, float), where=tot > 0)
        a.imshow(P, cmap="Blues", vmin=0, vmax=1)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j]:
                    a.text(j, i, f"{P[i, j]:.0%}\n{M[i, j]}", ha="center", va="center", fontsize=7.5,
                           color="white" if P[i, j] > 0.55 else INK)
        a.set_xticks(range(len(lab)))
        a.set_xticklabels(lab, rotation=35, ha="right")
        a.set_yticks(range(len(lab)))
        tots = M.sum(axis=1)
        a.set_yticklabels([f"{l} ({tots[i]})" for i, l in enumerate(lab)])
        a.set_xlabel("predicted")
        a.set_ylabel("true (boxes)")
        a.set_title(sub, loc="left", fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=115, facecolor=BG)
    plt.close(fig)


def size_chart(gt_table, pred_table, cls, thr, path):
    """gt_table: DataFrame index = size bin, columns found/weak/none. pred_table: index = bin, columns tp/fp."""
    style()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    a = ax[0]
    clean(a)
    x = np.arange(len(gt_table))
    w = 0.7
    a.bar(x, gt_table["found"], w, color=BLUE, label=f"found (conf >= {thr})", edgecolor=BG, linewidth=1.5)
    a.bar(x, gt_table["weak"], w, bottom=gt_table["found"], color=YELLOW, label=f"weak box only (conf < {thr})",
          edgecolor=BG, linewidth=1.5)
    a.bar(x, gt_table["none"], w, bottom=gt_table["found"] + gt_table["weak"], color=GREY, label="no box at all",
          edgecolor=BG, linewidth=1.5)
    tot = gt_table[["found", "weak", "none"]].sum(axis=1)
    for i, (idx, n) in enumerate(tot.items()):
        if n > 0:
            a.text(i, n + tot.max() * 0.01, f"{int(n)}\n{gt_table['found'][idx] / n:.0%} found", ha="center",
                   va="bottom", fontsize=9)
    a.set_xticks(x)
    a.set_xticklabels(gt_table.index.astype(str))
    a.set_xlabel(f"true {cls} size (px, sqrt of box area)")
    a.set_ylabel(f"{cls} boxes")
    a.set_ylim(0, max(tot.max() * 1.3, 1))
    a.set_title("What the model did, by true size", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9, loc="upper right")
    b = ax[1]
    clean(b)
    x2 = np.arange(len(pred_table))
    b.bar(x2, pred_table["tp"], w, color=BLUE, label=f"correct {cls}", edgecolor=BG, linewidth=1.5)
    b.bar(x2, pred_table["fp"], w, bottom=pred_table["tp"], color=ORANGE, label="false alarm", edgecolor=BG,
          linewidth=1.5)
    t2 = pred_table["tp"] + pred_table["fp"]
    for i, n in enumerate(t2):
        if n > 0:
            b.text(i, n + max(t2.max(), 1) * 0.01, f"{int(n)}", ha="center", va="bottom", fontsize=9)
    b.set_xticks(x2)
    b.set_xticklabels(pred_table.index.astype(str), fontsize=9)
    b.set_xlabel("predicted box size (px)")
    b.set_ylabel(f"{cls} predictions (conf >= {thr})")
    b.set_title("Predicted boxes, by predicted size", loc="left", fontsize=11)
    b.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=BG)
    plt.close(fig)


def pr_chart(curves, path, title):
    """curves: list of dicts: name, recall, precision (arrays), f1_thr (list of (thr, f1 lenient)), best (rec, prec)."""
    style()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for k, c in enumerate(curves):
        col = SERIES[k % len(SERIES)]
        ax[0].plot(c["recall"], c["precision"], color=col, lw=2, label=f"{c['name']}  AP {c['ap']:.3f}")
        ax[0].plot(*c["best"], "o", color=col, ms=7, mec=BG, mew=1.5)
        t, f = zip(*c["f1_thr"])
        ax[1].plot(t, f, color=col, lw=2, label=c["name"])
    clean(ax[0], "both")
    ax[0].set_xlabel("recall")
    ax[0].set_ylabel("precision")
    ax[0].set_xlim(0, 1)
    ax[0].set_ylim(0, 1.02)
    ax[0].set_title(f"{title}: precision-recall (dot = best F1)", loc="left", fontsize=10)
    ax[0].legend(frameon=False, fontsize=9)
    clean(ax[1], "both")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("confidence threshold")
    ax[1].set_ylabel("F1")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("F1 against threshold", loc="left", fontsize=10)
    if len(curves) > 1:
        ax[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=BG)
    plt.close(fig)


def tile(img, center, boxes, label, half=32, scale=3):
    """RGB and IR crop side by side, centred on `center` (x1,y1,x2,y2). boxes: list of (box, (R,G,B)) to draw."""
    box = center
    cx, cy = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
    h, w = img.shape[:2]
    x0, y0 = min(max(cx - half, 0), w - 2 * half), min(max(cy - half, 0), h - 2 * half)
    rgb = np.ascontiguousarray(img[y0:y0 + 2 * half, x0:x0 + 2 * half, [2, 1, 0]])
    ir = np.repeat(img[y0:y0 + 2 * half, x0:x0 + 2 * half, 3:4], 3, axis=2)
    out = []
    for im in (rgb, ir):
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST).copy()
        for b, col in boxes:
            cv2.rectangle(im, (int((b[0] - x0) * scale), int((b[1] - y0) * scale)),
                          (int((b[2] - x0) * scale), int((b[3] - y0) * scale)), col, 1)
        out.append(im)
    t = np.hstack(out)
    cv2.rectangle(t, (0, 0), (t.shape[1], 14), (30, 30, 30), -1)
    cv2.putText(t, label, (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)
    return t


def gallery(tiles, path, cols=3):
    """tiles: list of equal-sized arrays (RGB)."""
    if not tiles:
        return False
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 252))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    return True
