# annotations/

How the labels of UAV-CB are made and what we know about them. The authors' labels are **never edited**; our YOLO labels are made from them by a script.

## What the authors give

- Per picture pair, two **LabelMe JSON** files: `<category>/visible/<category>_visible_<uav>_<frame>.json` (RGB, 1920 x 1080) and `<category>/thermal/<category>_thermal_<uav>_<frame>.json` (thermal, 640 x 512). 3,393 pairs, 6,786 files.
- Checked on 2026-11-29 over all 6,786 files: exactly **one shape per file**, a `rectangle` with **4 points**, label `drone`, `difficult` is False everywhere, `attributes` and `flags` are empty, no group ids. Three LabelMe versions made the files (2.5.3: 312 files, 2.5.4: 4,488, 3.2.6: 1,986). Use the minimum and maximum of the points as the box (the authors say 2 or 4 points can occur; here all have 4).
- The two boxes of a pair are **drawn on their own picture** (the RGB box on the RGB picture, the thermal box on the thermal picture). The two pictures are only coarsely registered, so the two boxes of one drone are a median 8 px apart in thermal pixels (90th percentile 25 px; drones are 28 px median): the labels are right, the pictures are not aligned. See `metadata/pairs.csv` (`gap_px`).
- No attributes (day/night, distance, difficulty), no scene or sequence id, no EXIF. Timestamps are burned into the pictures only.
- Integrity: `authors_files.sha256` has the hashes of the archive and the split zip as downloaded.

## What we make from them (`tools/convert_uavcb.py`, `tools/make_uavcb_rgblabels.py`)

| Label set | Box | Used for | Where it is written |
|---|---|---|---|
| **thermal (IR) label** | the thermal box, class 0 `drone`, normalised to 640 x 512 | the IR-only, early fusion, mid fusion and late fusion models (the labels follow the IR picture, as in the fusion datasets before) | `<data>/uav-cb/fusion/labels`, copied to `ir/labels` |
| **RGB label** | the RGB box mapped into the thermal frame with the fixed affine map (fitted on the train pairs only, `fusion/rgb2ir.json`), clipped to the frame | the RGB-only model, so that the model is trained on a box that sits on its own picture | `<data>/uav-cb/rgb_own/labels` |

Six pairs (4 train, 2 val) have an RGB box outside the warped frame and are left out of the RGB-only lists. An RGB-only model trained on the thermal box was a mistake (AP 0.17 instead of 0.57): always use the label of the picture the model sees.

## Fixes

None so far: no label error was found. The older RGBT-Tiny work had a fix system (`annotations/vN/fixes.csv` applied by a script, labels v0 plus fixes = labels vN) for wrong or missing drone boxes; it is in the git history, commit `3dbb2b4` (`git checkout 3dbb2b4`). If label errors are found in UAV-CB, add them the same way (a small table of corrections, never edit the authors' JSON) and make a new label version.
Open checks: how loose the boxes are on 15 to 20 px drones; whether the rare very large boxes (>64 px) are drawn consistently; the pairs where the drone is hardly visible in IR (the 57 false negatives of the mid fusion model, see the README of the repo).
