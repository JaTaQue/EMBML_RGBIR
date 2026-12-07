# results/

**This folder holds only the runs of the main model** (early fusion + RGB dropout, `fusion_uavcb_sgd_sh24_drop03_e60_s0..2`). The rows, records and test metrics of all other runs (IR only, RGB only, early / mid / late fusion, s models, control) are in the git history before commit `fba8ae1` (`git show 4b4ecf9:results/runs.csv`); the comparison table below is built from them.

What the team trained on UAV-CB, one row per run, and the records of those runs. The models that matter (5 to 8 MB each) are in `../models/`.

```
results/
  runs.csv           one row per saved run: settings and the VAL metrics of the last epoch (tools/save_run.py)
  test_metrics.csv   one row per run: COCO AP on the official TEST split, recall at fixed false alarms, parameters, GFLOPs, ms (tools/eval_coco.py --csv)
  <run name>/        run_info.yaml and results.csv (the per-epoch curve) of that run
models/
  <run name>_best.pt only the important models: the main model fusion_uavcb_sgd_sh24_drop03_e60_s0 and the comparison models ir_uavcb_sgd_e60_s0, fusion_uavcb_sgd_sh24_e60_s0, midfusion_uavcb_sgd_sh24_e60_s0, rgb_own_uavcb_e30_s0
```

## Add a run

```
python tools/save_run.py runs/<name> --note "why this run, what it showed"           # add --model to keep the weights
python tools/eval_coco.py --split test --csv results/test_metrics.csv <name>:<set>   # set = fusion, ir or rgb_own
```
Then commit `results/` (and `models/`) on a branch and open a pull request. A row is never edited and a model is never replaced: if something was wrong, make a new run with a new name.
Mid-fusion weights need `tools/` on the python path to load (`from midfusion import MidFusionModel` is inside the pickle).

## Main table (mean ± standard deviation over seeds; AP = COCO AP over IoU 0.5 to 0.95)

Val = the 679 val pictures, last epoch (Ultralytics); test = the 682 test pictures, `best.pt` (chosen on val), pycocotools. n = YOLO26n, s = YOLO26s. IR and early / mid fusion are scored against the thermal boxes, the RGB-only model against the RGB boxes.

| Model | Recipe | Seeds | Val AP | Test AP | Test AP50 | Test AP75 | Test recall at 0.05 FA/pic | Params (M) | GFLOPs (640x512) |
|---|---|---|---|---|---|---|---|---|---|
| IR only (n) | AdamW auto, 30 ep | 3 | 0.581 ± 0.011 | 0.575 ± 0.002 | 0.910 ± 0.003 | 0.649 ± 0.007 | 0.855 ± 0.007 | 2.5339 | 4.6755 |
| RGB only (n, RGB boxes) | AdamW auto, 30 ep | 3 | 0.567 ± 0.002 | 0.574 ± 0.005 | 0.908 ± 0.003 | 0.640 ± 0.009 | 0.846 ± 0.004 | 2.5339 | 4.6755 |
| Early fusion (n) | AdamW auto, 30 ep | 3 | 0.518 ± 0.003 | 0.516 ± 0.010 | 0.834 ± 0.006 | 0.567 ± 0.029 | 0.737 ± 0.005 | 2.534 | 4.6991 |
| IR only (n) | SGD, 60 ep | 3 | 0.596 ± 0.002 | 0.592 ± 0.004 | 0.916 ± 0.003 | 0.672 ± 0.008 | 0.880 ± 0.008 | 2.5339 | 4.6755 |
| Early fusion (n) | SGD, RGB shift 24, 60 ep | 3 | 0.593 ± 0.004 | 0.587 ± 0.009 | 0.906 ± 0.002 | 0.675 ± 0.024 | 0.869 ± 0.005 | 2.534 | 4.6991 |
| **Mid fusion (n)** | SGD, RGB shift 24, 60 ep | 3 | 0.601 ± 0.002 | 0.606 ± 0.007 | 0.940 ± 0.005 | 0.687 ± 0.011 | 0.918 ± 0.003 | 4.0965 | 7.6489 |
| IR only (s) | SGD, 60 ep | 2 | 0.609 ± 0.000 | 0.602 ± 0.006 | 0.928 ± 0.003 | 0.690 ± 0.010 | 0.898 ± 0.001 | 9.9486 | 17.9092 |
| Early fusion (s) | SGD, RGB shift 24, 60 ep | 2 | 0.618 ± 0.002 | 0.606 ± 0.001 | 0.933 ± 0.000 | 0.689 ± 0.007 | 0.901 ± 0.003 | 9.9489 | 17.9564 |
| IR only (n), control: the seed-0 IR model trained 60 more epochs | SGD, 60 more ep | 1 | 0.604 | 0.598 | 0.919 | 0.686 | 0.886 | 2.5339 | 4.6755 |

Reading:
- **The recipe matters more than the fusion type at first.** With Ultralytics `optimizer=auto` (it picked AdamW and ignored `lr0`) and 30 epochs, early fusion looked 6 AP points worse than IR-only. With SGD lr 0.01 and 60 epochs the gap shrank to 0.005 AP (inside seed noise); the RGB shift augmentation (RGB moved by up to 24 px in training) helped at 30 epochs (+0.02 val) and was neutral at 60.
- **Mid fusion is the best fusion we have:** AP 0.606 against 0.592 for IR-only and 0.587 for early fusion, AP50 0.940 against 0.916, recall at 0.05 false alarms per picture 0.918 against 0.880, for 4.1 M parameters and 7.6 GFLOPs (early fusion s has the same AP with 2.4 times the parameters and 2.4 times the GFLOPs). It is better than IR-only on every seed (AP +0.017, +0.014, +0.010).
- **But the margin is small on val** (mid fusion 0.601 against IR-only 0.596, +0.005, inside seed noise) and larger on test (+0.014). The test split was scored several times during the work (round 0, the finalists, late fusion, mid fusion, the control): the recipe was chosen on val, but the choice of what to try next saw test numbers. State the gain with this caveat.
- **Control for the extra training of mid fusion** (it starts from trained IR and RGB models and trains 60 more epochs): the IR model trained 60 more epochs without RGB (seed 0) reaches test AP 0.598, AP50 0.919, recall 0.886, against 0.594, 0.914, 0.880 before, so extra training explains about +0.004 AP of the +0.017; what is left for mid fusion over the control on seed 0 is AP +0.013, AP50 +0.026, recall +0.035. One seed only.
- The two s rows have 2 seeds. Early fusion s (0.606) is about level with mid fusion n (0.606) at 2.4 times the cost.

## Late fusion (no training): IR boxes, RGB changes the score

IR model (SGD, 60 ep) plus the older RGB model (AdamW, 30 ep, RGB boxes) of the same seed, score = 0.7 x IR + 0.3 x the best RGB detection within one box length (rule chosen on val, seed 0; `tools/late_fusion_uavcb.py`). Test, 3 seeds:

| | AP | AP50 | Recall at 0.05 FA/pic |
|---|---|---|---|
| IR only (n) | 0.592 | 0.916 | 0.880 |
| IR + RGB late fusion | 0.594 | 0.926 | 0.895 |

AP does not move (the box comes from IR); AP50 and recall gain about +0.010 and +0.015 on every seed. Cost: two models, 5.1 M parameters, 9.4 GFLOPs.

## TP, FP, FN at a threshold chosen on val (`tools/counts_uavcb.py`)

Test, 682 pictures with one drone each, threshold = best F1 on val (0.35 to 0.45), mean of 3 seeds:

| Model | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| IR only | 590.7 | 22.3 | 91.3 | 0.964 | 0.866 | 0.912 |
| Early fusion | 584.3 | 20.0 | 97.7 | 0.967 | 0.857 | 0.909 |
| Mid fusion | 622.3 | 20.7 | 59.7 | 0.968 | 0.913 | 0.939 |

Precision is the same for all three (about 20 false alarms in 682 pictures); mid fusion leaves 35% fewer drones undetected.

## Where the models fail (`tools/analyze_uavcb.py`, `tools/viz_fn_uavcb.py`; seed 0, mid fusion, threshold 0.35: 57 FN)

- Why missed: 34 had a box on the drone with confidence below the threshold (low confidence), 12 a confident box in the wrong place, 11 had no box at all.
- By background (FN / pictures): ground 10/35, building 29/239, vegetation 14/181, powerline 4/111, cloud 0/116. By drone size the FN are not unusually small (median 28 px); the FN pictures have a median RGB-IR gap of 14.5 px against 7.9 px on all test pictures.
- Early fusion (the better recipe) misses 26 pictures that IR-only finds; mid fusion finds all of those 26. Early fusion loses to IR-only mostly on buildings and ground and for the second, smaller drone model; the loss is small up to 20 px of RGB-IR gap and the old large dependence on the gap was a property of the poorly trained first recipe.

## Cost

Everything since 2026-11-28 22:00 cost about 2.96 EUR of HPC time (Slurm elapsed time times 0.0103 EUR per GPU minute; `taltech-history` lags). A 30-epoch YOLO26n run on this dataset takes 5 to 8 minutes, a 60-epoch one 10 to 15 minutes, YOLO26s about twice as much.
The screening runs behind the choice of recipe (one change at a time on seed 0: SGD, shift 12 / 24, RGB blanking, brightness augmentation, lr, 60 epochs, start from the IR model) ran on the HPC and are not in this table; their val numbers are in `project/experiments/uavcb.md` of the course repository (`ias0360`).
