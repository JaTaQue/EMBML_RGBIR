# v5_session_cap

Sampling recipe over the v5 train set. Status: pending human review; not trained.

- Meant to fix: S026 supplies 47% of all drone boxes; caps one session at 30% of any size x light bin.
- What could go wrong: does nothing about size, light or source imbalance; bins with one session stay unfixed.
- Bins: size, light; target natural; session cap 0.3; max repeat 4.
- recipe.csv: dataset, clip, frame, repeats (every train frame, at least 1). No frame is deleted. Expanded list: rgbt-tiny/splits/v5/labels_v1/fusion/sampling/v5_session_cap/train.txt.
- Built by tools/antiuav_sampling.py. val and test were not used.
