# auav_v5: Anti-UAV labels and the choices behind them

Status: **pending human review** (not approved, not trained on).

The labels themselves are not copied here (authors' data, research use only, and they are cheap to rebuild).
This folder holds the small text files that say exactly which videos and frames we use and why.

| File | What |
|---|---|
| `videos.csv` | all 318 raw videos: kept or dropped, the reason, scale, tx, ty, residual (px), challenge tags |
| `frames.csv` | the 3,517 kept frames: residual, drone in label, size, flags and reasons |
| `dropped_frames.csv` | the 5 frames left out (drone in black RGB area, drone only in RGB) |
| `freeze.yaml` | sha256 of every raw file, software versions, what the reproducibility check compares |
| `decisions.md` | every decision with its evidence (D0 to D14) |
| `DATASET_CARD.md` | one-page card, with what was NOT checked |

Label format: `fusion_v5/labels/<video>/<frame:05d>.txt`, YOLO `5 xc yc w h` (drone = class 5, empty file = no drone),
the IR drone box clipped to 640x512. Images: 4-channel PNG, R, G, B, IR, RGB warped onto the IR grid with IR = s*RGB + t.

## Rebuild (needs the raw Anti-UAV300 videos in `$EMBML_DATA/anti-uav/raw/`)

```
python tools/antiuav_freeze.py        # then compare prep/freeze.yaml raw_sha256 with freeze.yaml here
python tools/antiuav_audit.py
python tools/antiuav_register.py      # videos.csv (gates: median residual <= 5 px, plausible scale)
python tools/antiuav_convert.py       # PNGs, labels, frames.csv, dropped_frames.csv
python tools/build_lists.py v5 --images fusion --labels v1
python tools/verify_antiuav.py        # 9 checks, exits non-zero on a FAIL
```

Labels come from the authors' json and are the same on every computer. The PNGs are byte-identical only with the same OpenCV and ffmpeg
versions as in `freeze.yaml`. Split: `splits/v5/`. Metadata rows: `metadata/` (added by `tools/antiuav_add_metadata.py`).
