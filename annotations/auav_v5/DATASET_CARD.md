# Anti-UAV v5 extra data (train only)

**Status: pending human review.** The dataset is not approved. It has not been trained on.

| | |
|---|---|
| Source | Anti-UAV300 RGBT videos (raw/, 318 videos, 296,901 frames, 20 fps, IR 640x512, RGB 1920x1080), hashed in prep/freeze.yaml. Licence: not found in the raw folder, not checked online. |
| Use | Train only. Val and test stay RGBT-Tiny (split v5 = v4 + these videos; val and test identical to v4). The authors' own split is ignored. |
| Kept | 40 of 318 videos (12.6%), 18 of 37 recordings, 3,517 frames (every 10th), 3,490 with a drone, 27 background. |
| Format | 4-channel PNG 640x512, order R, G, B, IR (checked against the source). RGB is blurred (sigma 0.4/s) and warped onto the IR grid with IR = s*RGB + t, black where RGB has no pixels. Label = IR drone box, class 5, empty file = no drone. |
| Gates | Median residual of the drone-centre fit <= 5 px, and plausible scale (0.30 to 0.37 and within 5 MAD of the median, floor 0.02). Rule written before s was computed. |
| Frame rules | Dropped: drone only in RGB (2), drone in the black part of the warped RGB (3). Flagged, kept: frame residual > 10 px (382), drone not labelled in RGB (49), IR box jump (12). |
| Drones | Median 33 px (RGBT-Tiny train: 8 px). 99.7% of boxes are 12 px or larger. Only 12 boxes are in 6-12 px. |
| Light | Day 73%, night 24%, mixed 3% of boxes (from metadata/sessions.csv). No dusk. |

## Known differences from RGBT-Tiny (train drone boxes, measured)

Size 4.0x larger (KS 0.95), IR contrast 3.2x higher (KS 0.80), IR clutter 2.3x higher (KS 0.43), aspect 1.42 vs 1.14 (KS 0.37), no other object classes in the frames (RGBT-Tiny drone frames: 8% have some). Burned-in crosshair and text in RGB and IR pictures (seen in the overlays).

## What was NOT checked

- Registration was checked only with the drone centres. The independent background check failed its own calibration on RGBT-Tiny (median 0.92 px, p90 8.08 px; limit 1.5 and 3), so it is a report, not evidence: on the 40 kept videos it had a signal on 8, 6 of them above 3 px.
- Whether the drone is really inside the IR label box beyond the authors' labels; box tightness was measured by a rough blob test only.
- Frames with exist=0 are assumed to be drone-free; a drone out of the authors' labels would be a hidden false negative.
- Licence terms. Dusk. Weather. Motion speed. Any effect on a trained model.
- The val eval of the earlier run was not used (hard limit); failing properties of the current model were not looked at.

## Files

videos.csv, frames.csv, dropped_frames.csv, fusion_v5/, fusion_all.txt, metadata_v5/, analysis/, prep/, anti-uav-decisions.md, review_pack/ (all under anti-uav/); splits/v5/ and splits/v5/sampling/ in the repo; tools/antiuav_*.py, tools/verify_antiuav.py.
