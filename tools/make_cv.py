"""Make session-grouped cross-validation folds from split v4 (RGBT-Tiny only).

    python tools/make_cv.py            # writes splits/cv1_f0, cv1_f1, cv1_f2

Why: split v4 has drone boxes in only 3 val sessions, so one training run's score depends on which
2 or 3 sessions it is shown (the same recipe got drone F1 0.12 to 0.39 with different seeds). Here
every drone session outside the test split is the validation set once.

Rules:
  - The 4 test sessions of v4 stay test in every fold and are never used for training or choosing.
  - The 6 other drone sessions are paired, one pair per fold: each pair has one day or dusk and one
    night session. Of the 6 such pairings this one spreads the IR drone boxes of the 6-8 px and 8-12 px
    bins most evenly over the folds' val sets (checked by hand 2026-11-22, boxes from
    metadata/boxes_drone.csv, modality ir):
        f0: S026 (day, sky only)  + S022 (night, waterside)   6-8 px 2657, 8-12 px 2308, 12+ 1019
        f1: S018 (day, waterside) + S024 (night, waterside)   6-8 px 1422, 8-12 px 1483
        f2: S021 (dusk, sky only) + S005 (night, plaza)       <6 px 356, 6-8 px 822, 8-12 px 452
    Limits: 12+ px drones exist (outside test) only in S026, so only f0 val has them; <6 px drones are
    mostly S005, so they are mainly in f2 val. Sessions are not cut.
  - Drone-free sessions go to the folds' val by a random search (seed 0, 20000 swaps) that makes each
    fold's val about equally large (frames) and its light (day/night/dusk/mixed) and scene-type shares
    close to the shares of all non-test frames. Everything else is train.
  - A group is never cut (sessions stay whole), so check_split.py passes for each fold.

Output per fold: splits/cv1_f<k>/assignment.csv (same columns as v4) and config.yaml. Build lists
with tools/build_lists.py cv1_f0 --images fusion --labels v1, as for any other version.
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDS = [["S026", "S022"], ["S018", "S024"], ["S021", "S005"]]


def main():
    rows = list(csv.DictReader(open(ROOT / "splits/v4/assignment.csv")))
    frames = {r["clip"]: int(r["n_frames"]) for r in csv.DictReader(open(ROOT / "metadata/clips.csv"))}
    sess = {r["session"]: r for r in csv.DictReader(open(ROOT / "metadata/sessions.csv"))}
    group_frames = defaultdict(int)
    split_of = {}
    for r in rows:
        group_frames[r["group"]] += frames[r["clip"]]
        split_of[r["group"]] = r["split"]
    drone = {g for g in group_frames if int(sess[g]["n_drone_boxes"]) > 0}
    test = {g for g, s in split_of.items() if s == "test"}
    assert {g for f in FOLDS for g in f} == drone - test, "folds must cover the non-test drone sessions"

    val = [list(f) for f in FOLDS]
    free = sorted(g for g in group_frames if g not in drone and g not in test)
    pool = [g for g in group_frames if g not in test]
    cats = {c: [sess[g][c] for g in group_frames] for c in ("light", "scene_type")}

    def shares(groups, col):
        tot = defaultdict(int)
        for g in groups:
            tot[sess[g][col]] += group_frames[g]
        n = sum(tot.values()) or 1
        return {c: tot[c] / n for c in set(cats[col])}

    ref = {col: shares(pool, col) for col in ("light", "scene_type")}

    def cost(assign):
        folds = [FOLDS[k] + [g for g in free if assign[g] == k] for k in range(3)]
        sizes = [sum(group_frames[g] for g in f) for f in folds]
        c = (max(sizes) - min(sizes)) / (sum(sizes) / 3)
        for f in folds:
            for col in ref:
                s = shares(f, col)
                c += sum(abs(s[x] - ref[col][x]) for x in ref[col]) / 3
        return c

    rng = random.Random(0)
    assign = {g: rng.randrange(3) for g in free}
    best = cost(assign)
    for _ in range(20000):
        g = rng.choice(free)
        old = assign[g]
        assign[g] = rng.randrange(3)
        c = cost(assign)
        if c <= best:
            best = c
        else:
            assign[g] = old
    for g in free:
        val[assign[g]].append(g)
    total = [sum(group_frames[g] for g in f) for f in val]
    print("search cost", round(best, 3))

    for k, v in enumerate(val):
        out = ROOT / f"splits/cv1_f{k}"
        out.mkdir(exist_ok=True)
        with open(out / "assignment.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["dataset", "clip", "group", "split"])
            for r in rows:
                s = "test" if r["group"] in test else ("val" if r["group"] in v else "train")
                w.writerow([r["dataset"], r["clip"], r["group"], s])
        drone_val = [g for g in v if g in drone]
        lines = ["version: cv1_f%d" % k, "unit: group", "dataset: rgbt only (made from splits/v4 by tools/make_cv.py)",
                 "test: the 4 v4 test sessions, unchanged", f"val_drone_sessions: {drone_val}",
                 f"val_sessions: {sorted(v)}", f"val_frames: {total[k]}", "labels: v1"]
        (out / "config.yaml").write_text("\n".join(lines) + "\n")
        print(f"cv1_f{k}: val {total[k]} frames, drone sessions {drone_val}, {len(v)} sessions")


if __name__ == "__main__":
    main()
