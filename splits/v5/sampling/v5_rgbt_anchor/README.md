# v5_rgbt_anchor

Sampling recipe over the v5 train set. Status: pending human review; not trained.

- Meant to fix: Anti-UAV drones are 4x larger than the target drones and fill 29% of the drone boxes; RGBT-Tiny drone frames are repeated so Anti-UAV is at most 15% of the drone boxes.
- What could go wrong: RGBT-Tiny drone frames repeated about 2x or more: over-fitting to their few sessions; Anti-UAV may then do too little (it is only large drones).
- Bins: size, light; target natural; session cap 0.4; max repeat 8.
- recipe.csv: dataset, clip, frame, repeats (every train frame, at least 1). No frame is deleted. Expanded list: rgbt-tiny/splits/v5/labels_v1/fusion/sampling/v5_rgbt_anchor/train.txt.
- Built by tools/antiuav_sampling.py. val and test were not used.
