# tools/

Scripts for the UAV-CB work, in the order you use them. Every script has a docstring with its options (`python tools/<name>.py --help`). Set the data folder once per computer:

```
export EMBML_DATA=<your data folder>      # holds uav-cb/ (see the README of the repo)
```

## 1. Data: authors' files to training pictures (run once)

| Script | What it does | Output |
|---|---|---|
| `convert_uavcb.py` | authors' pairs to 4-channel PNG (R, G, B, IR, RGB warped onto the thermal frame with one fixed map fitted on the train pairs) and YOLO labels from the thermal box, class 0 `drone`; official split | `<data>/uav-cb/fusion/{images,labels}`, lists, `fusion.yaml`, `rgb2ir.json`, `pairs.csv`; in git: `splits/official/` |
| `make_uavcb_variants.py` | the RGB-only and IR-only (3-channel) copies of the same pictures | `<data>/uav-cb/rgb/`, `ir/` |
| `make_uavcb_rgblabels.py` | labels of the RGB-only model from the RGB boxes (mapped with the same map), so the RGB model is trained on its own boxes | `<data>/uav-cb/rgb_own/` (link the pictures: `cp -al rgb/images rgb_own/images`) |
| `make_uavcb_metadata.py` | one row per pair: split, background, drone model, box sizes, RGB-IR gap | `metadata/pairs.csv` |

## 2. Models and training

| Script | What it does |
|---|---|
| `make_4ch_weights.py` | a pretrained 3-channel YOLO to 4 channels (the IR filter starts as the mean of the RGB filters) |
| `make_4ch_from_ir.py` | a 4-channel start from a trained IR-only model (RGB filters = 0): it starts as exactly that IR model |
| `make_midfusion_init.py` | the start of a mid-fusion model from a trained IR-only and a trained RGB-only model (`midfusion.py`) |
| `midfusion.py` | the mid-fusion model (a second backbone for RGB, fused into the IR path at P3, P4, P5) and its trainer. Pickled models need `tools/` on the python path (every script here has it) |
| `augment_4ch.py` | training augmentations for 4-channel batches: RGB shift, RGB blanked, brightness and contrast |
| `train.py` | train with Ultralytics and keep a record of the run (`run_info.yaml`); `--aug-combo "shift=24,drop=0.3,channels=1"`, `--midfusion`. Always set `optimizer=SGD lr0=0.01` explicitly: `optimizer=auto` ignores `lr0` and picks AdamW |
| `../hpc/train.sbatch` | the same on the TalTech HPC (`sbatch hpc/train.sbatch <yaml> <model> <name> key=value ...`) |

Example (the main model: early fusion, 60 epochs, SGD, RGB shift 24 px, RGB blanked in 30% of the pictures):
```
python tools/train.py --data-yaml $EMBML_DATA/uav-cb/fusion/fusion.yaml --model weights/yolo26n_4ch.pt \
    --name fusion_uavcb_sgd_sh24_drop03_e60_s0 --aug-combo "shift=24,drop=0.3" \
    imgsz=640 batch=16 seed=0 epochs=60 optimizer=SGD lr0=0.01 deterministic=True patience=0 hsv_h=0 hsv_s=0 hsv_v=0
```

## 3. Evaluation and analysis

| Script | What it does |
|---|---|
| `eval_coco.py` | COCO AP (pycocotools), AP50, AP75, AP by size, recall at fixed false alarms per picture, parameters, GFLOPs and ms; `--csv results/test_metrics.csv` appends rows. Weights: `best.pt` |
| `counts_uavcb.py` | TP, FP, FN, precision, recall at a confidence threshold chosen on val (max F1) and applied to test, 3 seeds; IR only, the main model (`--early-run` changes it) and mid fusion if its runs are in `runs/` |
| `early_vs_ir_report.py`, `pr_val.py` | precision-recall curve, recall per background and the reasons for misses of IR only against the main model (test), and the PR curve on val |
| `recall_table.py` | recall at the val-chosen threshold for the trainings table (groups whose run folders are missing are skipped) |
| `late_fusion_uavcb.py` | late fusion of an IR and an RGB model (the IR model gives the box, the RGB model changes the score); the rule is chosen on val |
| `analyze_uavcb.py` | hit rate and IoU by drone size, RGB-IR gap, background and drone model; Spearman correlations |
| `viz_early_fusion_errors.py`, `viz_fn_uavcb.py` | figures: pictures that early fusion misses and IR-only finds, the missed drones (FN) of one model by cause (default: the main model) |

## 4. Keeping results

| Script | What it does |
|---|---|
| `save_run.py` | one row in `results/runs.csv` (val metrics of the last epoch), the run records in `results/<run>/`, optionally the model in `models/` |
| `common.py` | `data_dir()`: the data folder from `--data` or `EMBML_DATA` |

The analysis scripts (`analyze_uavcb.py`, `counts_uavcb.py`, ...) load models from `runs/<name>/weights/best.pt` (not in git); the weights of the main model are in `models/`: copy them to `runs/<name>/weights/best.pt` to use the tools without retraining.

Scripts for the earlier datasets (RGBT-Tiny, Anti-UAV: conversion, label fixes, sessions, metadata, split building, cross-validation, copy-paste, evaluation of the drone class) are in the git history, commit `3dbb2b4` (`git checkout 3dbb2b4`).
