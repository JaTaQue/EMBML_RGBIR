# EMBML_RGBIR

RGB + IR drone detection on small hardware, on the **UAV-CB** dataset. This page explains the data, split, training and results part of the repo.
(The earlier work on RGBT-Tiny and Anti-UAV is in the git history, commit `3dbb2b4` (`git checkout 3dbb2b4`).)

## What is where

| Folder | What it holds |
|---|---|
| `tools/` | scripts to convert the data, train, evaluate and make figures (`tools/README.md` lists them in the order you use them) |
| `splits/official/` | the authors' train / val / test split as a table (`assignment.csv`, `config.yaml`) |
| `annotations/` | how the labels are made from the authors' LabelMe boxes, what is known about them, hashes of the authors' files |
| `metadata/pairs.csv` | one row per picture pair: split, background, drone model, box sizes, RGB-IR box gap |
| `results/`, `models/` | the runs of the main model (`runs.csv` val, `test_metrics.csv` test), the comparison tables and findings (`results/README.md`), and the models that matter. The records of the other runs are in the git history before commit `fba8ae1` |
| `hpc/` | the Slurm script for the TalTech HPC |
| `raspberry/` | the Raspberry Pi 5 pipeline (stream simulator, detector, tracker, benchmark; Hailo-8 runtime) |
| `data_eval/`, `eval_results/`, `models/first_hef_RGB_hailo_model/` | outputs and the model of the first Pi 5 + Hailo run (an older RGB-only model of another dataset; to be redone with a UAV-CB model) |

The pictures are **not** in git (the dataset licence is CC BY-NC 4.0, and the files are 3 GB). Only small text files are in git.

## The dataset in five lines

[UAV-CB](https://github.com/hye999/UAV-CB) (Huang et al., CVPR 2026): 3,393 RGB-thermal picture pairs of one drone each, five backgrounds (building, cloud, ground, powerline, vegetation), two drone models. RGB 1920 x 1080, thermal 640 x 512, **hardware-synchronised but not pixel-registered** (the two boxes of one drone are a median 8 px apart in thermal pixels; drones are 28 px median). Official split 2,032 / 679 / 682, **random over pictures**: the same places are in train, val and test, so it does not measure generalisation to new places. Facts and caveats: `annotations/README.md`, `splits/official/config.yaml`.

## Quick start

```
pip install -r requirements.txt                    # Python 3.12
export EMBML_DATA=<your data folder>               # will hold uav-cb/
# 1. put the authors' files in $EMBML_DATA/uav-cb/data (unzip the 3 GB archive) and the split lists in $EMBML_DATA/uav-cb/split
#    (UAV-CB_split.zip from the authors' GitHub page); hashes: annotations/authors_files.sha256
python tools/convert_uavcb.py                      # 4-channel PNGs + IR labels + splits/official
python tools/make_uavcb_variants.py                # RGB-only and IR-only copies
python tools/make_uavcb_rgblabels.py               # RGB boxes for the RGB-only model
(cd $EMBML_DATA/uav-cb && cp -al rgb/images rgb_own/images)
python tools/make_uavcb_metadata.py                # metadata/pairs.csv
python tools/make_4ch_weights.py --model weights/yolo26n.pt --out weights/yolo26n_4ch.pt   # needed for the fusion model
# the main model: early fusion, RGB shifted up to 24 px and blanked in 30% of the pictures
python tools/train.py --data-yaml $EMBML_DATA/uav-cb/fusion/fusion.yaml --model weights/yolo26n_4ch.pt --name fusion_uavcb_sgd_sh24_drop03_e60_s0 \
    --aug-combo "shift=24,drop=0.3" imgsz=640 batch=16 seed=0 epochs=60 optimizer=SGD lr0=0.01 deterministic=True patience=0 hsv_h=0 hsv_s=0 hsv_v=0
python tools/eval_coco.py --split test fusion_uavcb_sgd_sh24_drop03_e60_s0:fusion
python tools/save_run.py runs/fusion_uavcb_sgd_sh24_drop03_e60_s0 --note "why this run, what it showed"
```

Get `yolo26n.pt` first (Ultralytics downloads it the first time you load it by name) and put it in `weights/`. Fusion needs the 4-channel copy; `train.py` stops if the model and the data differ in channels. Always set `optimizer=SGD lr0=0.01`: with `optimizer=auto` Ultralytics ignores `lr0` and picks AdamW, which made the first fusion runs look much worse than IR-only. The mid-fusion model and the training of a mid-fusion run are described in `tools/README.md`.

## Results in one table (official test, 682 pictures, YOLO26n, 3 seeds, COCO AP)

Numbers from `results/test_metrics.csv`; the same table with more columns and the val numbers is in `results/README.md`.

| Model | Recipe | AP | AP50 | Recall at 0.05 FA/pic | Parameters | GFLOPs |
|---|---|---|---|---|---|---|
| IR only | AdamW auto, 30 epochs | 0.575 | 0.910 | 0.855 | 2.53 M | 4.7 |
| RGB only (RGB boxes) | AdamW auto, 30 epochs | 0.574 | 0.909 | 0.846 | 2.53 M | 4.7 |
| Early fusion (4 channels) | AdamW auto, 30 epochs | 0.516 | 0.834 | 0.737 | 2.53 M | 4.7 |
| IR only | SGD, 60 epochs | 0.592 | 0.916 | 0.880 | 2.53 M | 4.7 |
| Early fusion | SGD, 60 epochs, RGB shift 24 px | 0.587 | 0.906 | 0.869 | 2.53 M | 4.7 |
| **Mid fusion** (two backbones) | SGD, 60 epochs, RGB shift 24 px | **0.606** | **0.940** | **0.918** | 4.10 M | 7.6 |
| **Early fusion + RGB dropout (main model)** | SGD, 60 epochs, RGB shift 24 px, RGB blanked in 30% of pictures | 0.591 | 0.915 | 0.870 | 2.53 M | 4.7 |

**Why the main model is early fusion with RGB dropout, not mid fusion.** UAV-CB has one kind of scene and a random split, so it cannot show how a model behaves on another camera. We therefore ran the models, without training on that data, on **Anti-UAV** (3,490 frames, 18 recordings) and **RGBT-Tiny** (these are test data only, the main model is trained on UAV-CB alone). Plain early fusion collapses at night there (AP50 0.75 against 0.86 for IR only; night with buildings 0.32 against 0.66) and mid fusion is the worst overall (0.71). With RGB dropout the night result is back at the IR level (0.87) and the model beats IR only by +0.061 AP50 [0.03, 0.10] (bootstrap by recording), at no loss on UAV-CB. Details and the other findings: `results/README.md`. Model: `models/fusion_uavcb_sgd_sh24_drop03_e60_s0_best.pt`.

**Known limits of the main model**
- **Small drones:** below about 12 px nothing is found (AP50 0.02 at 10 to 12 px, 0.38 at 12 to 15 px, RGBT-Tiny frames). Scale augmentation did not help; 960 px input helps the smallest but hurts 12 to 30 px and transfers worse to other cameras.
- **False alarms:** birds, airplanes and helicopters trigger a false drone alarm in 26 to 38% of frames (score 0.4). Negatives from other datasets only help on the camera they came from.
- **Night:** fixed by RGB dropout for clear sky, still weak with buildings in the picture (0.60 against 0.66 for IR only, one recording).
- **No clean test set:** the split is random over pictures and the test split was scored several times during the work. A mid-fusion control run (IR trained as long) is one seed only.

Read the numbers with care: seed noise is about 0.005 to 0.01 AP, and the UAV-CB val advantage of mid fusion over IR-only is +0.005 AP against +0.014 on test (COCO AP, the Ultralytics log shows a different value for the same models).

## Status and what is open

- **Done:** data conversion and split, IR, RGB, early, mid and late fusion, RGB dropout (main model, 3 seeds), external tests, ONNX export and INT8 of the convolutions (AP 0.566 against 0.570 FP32 on 100 test pictures, 3.0 MB, from a one-off script).
- **Open, in this order:** (1) compile the 4-channel FP32 ONNX with the Hailo DFC and measure it on the Pi 5 (the Pi code in `raspberry/` still runs the older RGB-only model; the 4-channel input needs the RGB picture warped with `rgb2ir.json` first); (2) write down the target: smallest drone size and the false-alarm rate the application can accept; (3) real small-drone and negative data from the target camera; (4) a test set from other places than the training set.

## Rules

- The authors' files and labels are never edited. Our YOLO labels are made by `tools/convert_uavcb.py` and `tools/make_uavcb_rgblabels.py` from the authors' boxes.
- A split version is never edited after use: a new split is a new folder in `splits/`.
- A row in `results/runs.csv` is never edited and a model in `models/` is never replaced: make a new run with a new name.
- Judge by **val**, report **test** once at the end; one seed is not a result (seed noise is about 0.005 to 0.01 AP).
- Always state the model's size and cost next to its accuracy (the `Parameters` and `GFLOPs` columns).
