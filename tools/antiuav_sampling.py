"""Step 8: balanced sampling variants of the v5 TRAIN set (recipes only; no frame is deleted, no split changes).

    python tools/antiuav_sampling.py [--data <data folder>]

A variant is a repeat count >= 1 for EVERY v5 train frame (RGBT-Tiny train + kept Anti-UAV). Frames without a drone
always have repeats 1 (decision S3). Drone frames get more repeats where their bins are rare or one session
dominates. val and test are never read (D9); the recipes use only train metadata
(<data>/anti-uav/metadata_v5/boxes_train.csv, frames_train.csv).

Method per variant: (1) session cap: in a size x light bin, if one session has more than the cap share of the
boxes (after repeats), the OTHER sessions of the bin are repeated more (never fewer than 1, so a big session
cannot be cut; a bin with one session cannot be fixed and is reported). (2) bin balance: bins with at least 50
boxes get multiplier (target share / natural share), scaled so the smallest multiplier is 1, clipped to the
repeat cap. A frame's repeats = its boxes' mean multiplier, rounded up or down by a fixed hash (seed 0).

Variants (all keep non-drone frames at 1):
  v5_sqrt_size_light   bins size x light, target share ~ sqrt(natural count) (between natural and uniform) over the bins under 20 px, session cap 0.4, max 6
  v5_rgbt_anchor       no bin balance, session cap 0.4, RGBT-Tiny drone frames repeated so Anti-UAV <= 15 % of drone boxes, max 8
  v5_session_cap       no bin balance, only the session cap 0.3, max 4

Writes splits/v5/sampling/<variant>/{recipe.csv, recipe.yaml, README.md} and, in the data folder,
rgbt-tiny/splits/v5/labels_v1/fusion/sampling/<variant>/{train.txt, fusion.yaml}; plus
<data>/anti-uav/analysis/sampling_*.csv and coverage_heatmap.png.
"""

import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import data_dir
from antiuav_lib import size_label, SIZE_LABELS

ROOT = Path(__file__).resolve().parents[1]
GAP_MIN = 50
VARIANTS = {
    "v5_sqrt_size_light": dict(bins=["size", "light"], target="sqrt", target_max_size=20, session_cap=0.4, max_rep=6, auav_share=None,
                               fix="the target drones are 6-20 px; inside that range the thin cells (night, 12-20 px) get more weight, halfway between natural and uniform",
                               risk="repeated drones of a few sessions (S018, S024) can be memorised; Anti-UAV 20+ px boxes lose relative weight only through the others being repeated"),
    "v5_rgbt_anchor": dict(bins=["size", "light"], target=None, target_max_size=None, session_cap=0.4, max_rep=8, auav_share=0.15,
                           fix="Anti-UAV drones are 4x larger than the target drones and fill 29% of the drone boxes; RGBT-Tiny drone frames are repeated so Anti-UAV is at most 15% of the drone boxes",
                           risk="RGBT-Tiny drone frames repeated about 2x or more: over-fitting to their few sessions; Anti-UAV may then do too little (it is only large drones)"),
    "v5_session_cap": dict(bins=["size", "light"], target=None, target_max_size=None, session_cap=0.3, max_rep=4, auav_share=None,
                           fix="S026 supplies 47% of all drone boxes; caps one session at 30% of any size x light bin",
                           risk="does nothing about size, light or source imbalance; bins with one session stay unfixed"),
}


def unit(key, p=0.0):
    """Deterministic number in [0,1) from a frame key (seed 0)."""
    return int(hashlib.md5(("0|" + key).encode()).hexdigest()[:8], 16) / 2**32


def multipliers(b, spec):
    """Per box multiplier (array) for one variant."""
    cols = spec["bins"]
    b = b.copy()
    b["bin"] = b[cols].astype(str).agg(" | ".join, axis=1)
    m = np.ones(len(b))
    cap = spec["max_rep"]
    # (0) source share (Anti-UAV at most this share of the drone boxes), before the session cap
    if spec["auav_share"]:
        au = (b.dataset == "auav").values
        na, nr = m[au].sum(), m[~au].sum()
        if na / (na + nr) > spec["auav_share"]:
            k = (1 - spec["auav_share"]) / spec["auav_share"] * na / nr
            m[~au] = np.minimum(m[~au] * k, cap)
    # (1) session cap per bin
    for bn, idx in b.groupby("bin").indices.items():
        sess = b.session.values[idx]
        if len(set(sess)) < 2:
            continue
        for _ in range(10):
            mass = pd.Series(m[idx]).groupby(sess).sum()
            top = mass.idxmax()
            share = mass[top] / mass.sum()
            if share <= spec["session_cap"] + 1e-9:
                break
            others = sess != top
            u = (1 - spec["session_cap"]) / spec["session_cap"] * mass[top] / mass[~mass.index.isin([top])].sum()
            m[idx[others]] = np.minimum(m[idx[others]] * u, cap)
    # (2) bin balance
    if spec["target"]:
        mass = pd.Series(m).groupby(b.bin.values).sum()
        nat = b.groupby("bin").size()
        ok = nat[nat >= GAP_MIN].index
        if spec["target_max_size"]:
            lo = {l: float(l.replace("<", "0-").replace("+", "-1e9").split("-")[0]) for l in SIZE_LABELS}
            ok = [i for i in ok if lo[i.split(" | ")[0]] < spec["target_max_size"]]
        w = np.sqrt(nat[ok]) if spec["target"] == "sqrt" else pd.Series(1.0, index=ok)
        t = w / w.sum()
        p = mass[ok] / mass[ok].sum()
        ratio = t / p
        mb = (ratio / ratio.min()).clip(1, cap)
        m = m * b.bin.map(mb).fillna(1.0).values
    return np.minimum(m, cap), b["bin"].values


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data")
    a = p.parse_args()
    data = data_dir(a.data)
    root = data / "anti-uav"
    ana = root / "analysis"
    b = pd.read_csv(root / "metadata_v5" / "boxes_train.csv", dtype={"frame": str})
    b["size"] = b.size_px.map(size_label)
    assert set(b.dataset) <= {"rgbt", "auav"}
    sha = hashlib.sha256((ROOT / "splits" / "v5" / "assignment.csv").read_bytes()).hexdigest()
    fold = data / "rgbt-tiny" / "splits" / "v5" / "labels_v1" / "fusion"
    # all train frames with their list lines
    frames = []
    for line in (fold / "train.txt").read_text().splitlines():
        if not line.strip():
            continue
        ab = os.path.normpath(os.path.join(fold, line))
        pth = Path(ab)
        frames.append(dict(dataset="auav" if "anti-uav" in ab else "rgbt", clip=pth.parent.name, frame=pth.stem, path=ab))
    fr = pd.DataFrame(frames)
    assert len(fr) == len(fr.drop_duplicates(["dataset", "clip", "frame"]))
    summary = []
    cells = {}
    for name, spec in VARIANTS.items():
        m, binlab = multipliers(b, spec)
        b["m"] = m
        fm = b.groupby(["dataset", "clip", "frame"]).m.mean().rename("mult").reset_index()
        r = fr.merge(fm, on=["dataset", "clip", "frame"], how="left")
        r["mult"] = r.mult.fillna(1.0)
        r["repeats"] = [max(1, int(np.floor(x) + (1 if unit(f"{d}/{c}/{f}") < x - np.floor(x) else 0)))
                        for d, c, f, x in zip(r["dataset"], r["clip"], r["frame"], r["mult"])]
        # box repeats = repeats of its frame
        b2 = b.merge(r[["dataset", "clip", "frame", "repeats"]], on=["dataset", "clip", "frame"])
        out = ROOT / "splits" / "v5" / "sampling" / name
        out.mkdir(parents=True, exist_ok=True)
        r[["dataset", "clip", "frame", "repeats"]].to_csv(out / "recipe.csv", index=False)
        sd = fold / "sampling" / name
        sd.mkdir(parents=True, exist_ok=True)
        lines = []
        for x in r.itertuples():
            lines += ["./" + os.path.relpath(x.path, sd)] * x.repeats
        (sd / "train.txt").write_text("\n".join(lines) + "\n")
        (sd / "fusion.yaml").write_text("\n".join([f"# {name}: repeated train frames; val and test are the v5 lists (identical to v4)",
                                                   f"path: {sd}", "train: train.txt", f"val: {fold / 'val.txt'}", f"test: {fold / 'test.txt'}",
                                                   "channels: 4", "names:"] + [f"  {i}: {n}" for i, n in enumerate(["ship", "car", "cyclist", "pedestrian", "bus", "drone", "plane"])]) + "\n")
        dr = r[r.mult != 1.0].shape[0]
        rep = r[r.repeats > 1]
        (out / "recipe.yaml").write_text("\n".join([
            f"variant: {name}", "status: PENDING HUMAN REVIEW (not trained, not compared)", f"assignment_sha256: {sha}",
            f"bins: {spec['bins']}", f"target: {spec['target'] or 'natural (no bin balance)'}", f"session_cap: {spec['session_cap']}",
            f"max_repeat: {spec['max_rep']}", f"min_bin_boxes_for_target: {GAP_MIN}", "non_drone_frames: repeats 1", "seed: 0",
            f"frames_total: {len(r)}", f"frames_per_epoch: {int(r.repeats.sum())}", f"frames_repeated: {len(rep)}",
            f"max_repeats: {int(r.repeats.max())}", f"mean_repeats_of_repeated: {rep.repeats.mean():.2f}"]) + "\n")
        (out / "README.md").write_text(f"# {name}\n\nSampling recipe over the v5 train set. Status: pending human review; not trained.\n\n"
                                       f"- Meant to fix: {spec['fix']}.\n- What could go wrong: {spec['risk']}.\n"
                                       f"- Bins: {', '.join(spec['bins'])}; target {spec['target'] or 'natural'}; session cap {spec['session_cap']}; max repeat {spec['max_rep']}.\n"
                                       "- recipe.csv: dataset, clip, frame, repeats (every train frame, at least 1). No frame is deleted. "
                                       "Expanded list: rgbt-tiny/splits/v5/labels_v1/fusion/sampling/" + name + "/train.txt.\n"
                                       "- Built by tools/antiuav_sampling.py. val and test were not used.\n")
        # coverage after (size x light), box mass
        cov = b2.groupby(["size", "light"]).apply(lambda g: pd.Series(dict(boxes_after=int(g.repeats.sum()), boxes_natural=len(g),
                                                  distinct_frames=g[["dataset", "clip", "frame"]].drop_duplicates().shape[0],
                                                  top_session=(g.groupby("session").repeats.sum().idxmax()),
                                                  top_session_share=round(g.groupby("session").repeats.sum().max() / g.repeats.sum(), 3))),
                                                  include_groups=False).reset_index()
        cov["dup_factor"] = (cov.boxes_after / cov.boxes_natural).round(2)
        cov.to_csv(ana / f"sampling_{name}_coverage_size_x_light.csv", index=False)
        cells[name] = cov
        src = b2.groupby(["dataset"]).repeats.sum()
        summary.append(dict(variant=name, frames_per_epoch=int(r.repeats.sum()), distinct_drone_frames_repeated=len(rep), max_repeats=int(r.repeats.max()),
                            mean_repeats_repeated=round(rep.repeats.mean(), 2), drone_boxes_after=int(b2.repeats.sum()),
                            share_auav_boxes_after=round(src.get("auav", 0) / b2.repeats.sum(), 3),
                            share_boxes_size_6_12_after=round(b2[b2["size"].isin(["6-8", "8-12"])].repeats.sum() / b2.repeats.sum(), 3),
                            top_session_share_boxes_after=round(b2.groupby("session").repeats.sum().max() / b2.repeats.sum(), 3)))
    nat_row = dict(variant="v5_natural (reference)", frames_per_epoch=len(fr), distinct_drone_frames_repeated=0, max_repeats=1, mean_repeats_repeated="",
                   drone_boxes_after=len(b), share_auav_boxes_after=round((b.dataset == "auav").mean(), 3),
                   share_boxes_size_6_12_after=round(b["size"].isin(["6-8", "8-12"]).mean(), 3),
                   top_session_share_boxes_after=round(b.session.value_counts(normalize=True).iloc[0], 3))
    pd.DataFrame([nat_row] + summary).to_csv(ana / "sampling_summary.csv", index=False)
    print(pd.DataFrame([nat_row] + summary).to_string())
    # heatmap: share of drone boxes per size x light, natural and after each variant
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lights = ["day", "mixed", "night"]
    def grid(df, col):
        g = df.pivot_table(index="size", columns="light", values=col, aggfunc="sum").reindex(index=SIZE_LABELS, columns=lights).fillna(0)
        return g / g.values.sum() * 100
    nat = b.groupby(["size", "light"]).size().rename("n").reset_index()
    panels = [("natural v5 train", grid(nat, "n"))] + [(k.replace("v5_", ""), grid(v, "boxes_after")) for k, v in cells.items()]
    fig, ax = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.8), constrained_layout=True)
    vmax = max(p_[1].values.max() for p_ in panels)
    for a_, (t, g) in zip(ax, panels):
        im = a_.imshow(g.values, cmap="viridis", vmin=0, vmax=vmax)
        a_.set_xticks(range(3), lights)
        a_.set_yticks(range(len(SIZE_LABELS)), SIZE_LABELS)
        a_.set_title(t, fontsize=10)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                a_.text(j, i, f"{g.values[i, j]:.1f}", ha="center", va="center", color="white" if g.values[i, j] < vmax * 0.6 else "black", fontsize=9)
    ax[0].set_ylabel("drone size (px)")
    fig.suptitle("Share of drone boxes (%) per size x light: natural and after balancing (v5 train)", fontsize=11)
    fig.savefig(ana / "coverage_heatmap.png", dpi=130)
    print("wrote", ana / "coverage_heatmap.png")


if __name__ == "__main__":
    main()
