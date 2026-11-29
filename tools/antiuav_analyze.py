"""Steps 5 and 7: compare Anti-UAV with RGBT-Tiny, selection bias of the 5 px limit, coverage, gaps, dominance.

    python tools/antiuav_analyze.py [--data <data folder>]

Reads <data>/anti-uav/metadata_v5/{boxes_train,frames_train}.csv (tools/antiuav_metadata.py), videos.csv,
prep/audit_videos.csv and metadata/sessions.csv. Uses TRAIN data only (D9). Writes <data>/anti-uav/analysis/:
compare_features.csv, selection_bias_*.csv, coverage_<pair>.csv, coverage_gaps.csv, dominance.csv,
coverage_edges.txt, analysis_summary.txt.

Rules fixed here: a feature is an OUTLIER if the Kolmogorov-Smirnov distance between Anti-UAV and RGBT-Tiny
train drone boxes is above 0.5, or the medians differ by a factor above 1.5. A coverage bin is a GAP if it has
fewer than 50 drone boxes in total (both sources together); DOMINATED if one session supplies more than 50 % of
its boxes (and the bin has at least 50 boxes).
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common import data_dir
from antiuav_lib import size_label, SIZE_LABELS, contrast_edges, contrast_label

ROOT = Path(__file__).resolve().parents[1]
GAP_MIN, DOM_SHARE = 50, 0.5


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data")
    a = p.parse_args()
    root = data_dir(a.data) / "anti-uav"
    md, out = root / "metadata_v5", root / "analysis"
    out.mkdir(exist_ok=True)
    b = pd.read_csv(md / "boxes_train.csv", dtype={"frame": str})
    fr = pd.read_csv(md / "frames_train.csv", dtype={"frame": str})
    b["size_bin"] = b.size_px.map(size_label)
    edges = contrast_edges(b.contrast_num.dropna())
    b["contrast_bin"] = b.contrast_num.map(lambda c: contrast_label(c, edges))
    b["clutter_bin"] = pd.cut(pd.to_numeric(b.ir_clutter, errors="coerce"), [-1, 5, 15, 1e9], labels=["flat", "mid", "busy"]).astype(str)
    b["other_classes"] = np.where(b.frame_n_plane + b.frame_n_pedestrian + b.frame_n_car + b.frame_n_cyclist + b.frame_n_bus + b.frame_n_ship > 0,
                                  "other objects", "drone only")
    b["aspect_bin"] = pd.cut(b.aspect, [0, 0.8, 1.25, 1e9], labels=["tall", "square", "wide"]).astype(str)
    (out / "coverage_edges.txt").write_text(f"IR contrast terciles (v5 train drone boxes): {edges}\nclutter bins: <=5 flat, 5-15 mid, >15 busy (std of the ring)\n"
                                           f"aspect bins: w/h <0.8 tall, 0.8-1.25 square, >1.25 wide\nsize bins: {SIZE_LABELS}\n")
    S = {k: b[b.dataset == k] for k in ("auav", "rgbt")}
    lines = []

    # --- step 5: feature comparison
    rows = []
    for f in ("size_px", "aspect", "contrast_num", "ir_clutter"):
        x, y = pd.to_numeric(S["auav"][f], errors="coerce").dropna(), pd.to_numeric(S["rgbt"][f], errors="coerce").dropna()
        ks = ks_2samp(x, y).statistic
        ratio = x.median() / y.median()
        rows.append(dict(feature=f, auav_median=round(x.median(), 2), rgbt_median=round(y.median(), 2), auav_p10=round(x.quantile(.1), 2),
                         auav_p90=round(x.quantile(.9), 2), rgbt_p10=round(y.quantile(.1), 2), rgbt_p90=round(y.quantile(.9), 2),
                         ks_distance=round(ks, 3), median_ratio=round(ratio, 2), outlier=int(ks > 0.5 or ratio > 1.5 or ratio < 1 / 1.5)))
    for f in ("rgb_visible",):
        rows.append(dict(feature="share of boxes with the drone also in RGB", auav_median=round(S["auav"][f].mean(), 3), rgbt_median=round(S["rgbt"][f].mean(), 3)))
    rows.append(dict(feature="share of drone frames with other objects", auav_median=round((S["auav"].other_classes == "other objects").mean(), 3),
                     rgbt_median=round((S["rgbt"].other_classes == "other objects").mean(), 3)))
    for k in ("day", "night", "dusk", "mixed"):
        rows.append(dict(feature=f"share of boxes, light {k}", auav_median=round((S["auav"].light == k).mean(), 3), rgbt_median=round((S["rgbt"].light == k).mean(), 3)))
    pd.DataFrame(rows).to_csv(out / "compare_features.csv", index=False)
    # share of drone-free frames
    dfree = fr.assign(drone=fr.n_drone > 0).groupby("dataset").drone.agg(["size", "sum"])
    lines.append("frames (train): " + dfree.to_string().replace("\n", " | "))
    # size bins by source
    sb = pd.crosstab(b.size_bin, b.dataset).reindex(SIZE_LABELS).fillna(0).astype(int)
    sb.to_csv(out / "size_bins_by_source.csv")
    lines.append("size bins (boxes) by source:\n" + sb.to_string())

    # --- selection bias: which videos the 5 px limit removed
    v = pd.read_csv(root / "videos.csv")
    au = pd.read_csv(root / "prep" / "audit_videos.csv")
    ses = pd.read_csv(ROOT / "metadata" / "sessions.csv")
    ses = ses[ses.dataset == "auav"]
    rec = {r: (s.light, s.scene_type, s.background, s.session) for s in ses.itertuples() for r in s.recordings.split()}
    v["light"] = v.recording.map(lambda r: rec[r][0])
    v["scene_type"] = v.recording.map(lambda r: rec[r][1])
    v["session"] = v.recording.map(lambda r: rec[r][3])
    v = v.merge(au[["video", "size_median_ir", "ir_contrast_median"]], on="video")
    v["size_bin"] = v.size_median_ir.map(size_label)
    v["failed"] = np.where(v.kept == 1, "kept", np.where(v.reason.str.contains("residual"), np.where(v.reason.str.contains("scale"), "residual and scale", "residual only"), "scale only"))
    def rate(col, name):
        t = v.groupby(col).agg(videos=("kept", "size"), kept=("kept", "sum"))
        t["kept_share"] = (t.kept / t.videos).round(3)
        t.to_csv(out / f"selection_bias_{name}.csv")
        return t
    for col, name in (("light", "light"), ("size_bin", "size"), ("scene_type", "scene"), ("official_split", "official_split"), ("recording", "recording")):
        t = rate(col, name)
        lines.append(f"kept share by {name}:\n" + t.to_string())
    tag_rows = []
    for tag in sorted({t for ts in v.challenge_tags.fillna("") for t in ts.split()}):
        has = v.challenge_tags.fillna("").map(lambda s: tag in s.split())
        tag_rows.append(dict(tag=tag, videos=int(has.sum()), kept=int(v[has].kept.sum()), kept_share=round(v[has].kept.mean(), 3)))
    tag_rows.append(dict(tag="(all)", videos=len(v), kept=int(v.kept.sum()), kept_share=round(v.kept.mean(), 3)))
    pd.DataFrame(tag_rows).to_csv(out / "selection_bias_tags.csv", index=False)
    lines.append("kept share by challenge tag:\n" + pd.DataFrame(tag_rows).to_string(index=False))
    v.groupby("failed").size().to_csv(out / "selection_bias_failure_kind.csv")
    v.to_csv(out / "videos_with_properties.csv", index=False)

    # --- step 7: coverage tables
    pairs = [("size", "light"), ("size", "source"), ("size", "contrast"), ("size", "clutter"), ("size", "rgb_visible"),
             ("light", "scene_type"), ("size", "other_classes")]
    b["source"] = b.dataset
    b["size"] = b.size_bin
    b["contrast"] = b.contrast_bin
    b["clutter"] = b.clutter_bin
    b["rgb_visible"] = b.rgb_visible.map({1: "rgb sees it", 0: "rgb does not"})
    fr_cols = ["dataset", "clip", "frame"]
    gaps, doms = [], []
    for c1, c2 in pairs:
        rows = []
        for (k1, k2), g in b.groupby([c1, c2]):
            top = g.session.value_counts()
            rows.append({c1: k1, c2: k2, "frames_auav": g[g.dataset == "auav"].drop_duplicates(fr_cols).shape[0],
                         "frames_rgbt": g[g.dataset == "rgbt"].drop_duplicates(fr_cols).shape[0],
                         "boxes_auav": int((g.dataset == "auav").sum()), "boxes_rgbt": int((g.dataset == "rgbt").sum()),
                         "boxes_total": len(g), "largest_session": top.index[0], "largest_session_share": round(top.iloc[0] / len(g), 3),
                         "sessions": g.session.nunique()})
        t = pd.DataFrame(rows)
        if c1 == "size":
            t["_o"] = t["size"].map(SIZE_LABELS.index)
            t = t.sort_values(["_o", c2]).drop(columns="_o")
        # empty cells: combos never seen
        have = {(r[c1], r[c2]) for r in rows}
        for k1, k2 in itertools.product(sorted(b[c1].unique(), key=lambda x: SIZE_LABELS.index(x) if x in SIZE_LABELS else x), sorted(b[c2].unique())):
            if (k1, k2) not in have:
                t.loc[len(t)] = {c1: k1, c2: k2, "frames_auav": 0, "frames_rgbt": 0, "boxes_auav": 0, "boxes_rgbt": 0, "boxes_total": 0,
                                 "largest_session": "", "largest_session_share": "", "sessions": 0}
        t.to_csv(out / f"coverage_{c1}_x_{c2}.csv", index=False)
        for r in t.itertuples(index=False):
            d = r._asdict()
            if d["boxes_total"] < GAP_MIN:
                gaps.append(dict(pair=f"{c1} x {c2}", bin=f"{d[c1]} | {d[c2]}", boxes_total=d["boxes_total"], boxes_auav=d["boxes_auav"], boxes_rgbt=d["boxes_rgbt"],
                                 note="empty" if d["boxes_total"] == 0 else "nearly empty (<50 boxes)"))
            elif d["largest_session_share"] > DOM_SHARE:
                doms.append(dict(pair=f"{c1} x {c2}", bin=f"{d[c1]} | {d[c2]}", boxes_total=d["boxes_total"], session=d["largest_session"],
                                 share=d["largest_session_share"], sessions_in_bin=d["sessions"]))
    pd.DataFrame(gaps).to_csv(out / "coverage_gaps.csv", index=False)
    pd.DataFrame(doms).to_csv(out / "dominance.csv", index=False)
    lines.append(f"gaps: {len(gaps)} bins; dominated bins: {len(doms)}")
    # session / recording shares of all drone boxes
    ss = b.groupby(["dataset", "session"]).size().sort_values(ascending=False)
    ss.to_csv(out / "session_share_of_boxes.csv")
    lines.append("top sessions by drone boxes:\n" + (ss / len(b)).round(3).head(8).to_string())
    (out / "analysis_summary.txt").write_text("\n\n".join(lines) + "\n")
    print("\n\n".join(lines))
    print(pd.DataFrame(rows).to_string() if False else "")
    print(pd.read_csv(out / "compare_features.csv").to_string())


if __name__ == "__main__":
    main()
