# v5_sqrt_size_light

Sampling recipe over the v5 train set. Status: pending human review; not trained.

- Meant to fix: the target drones are 6-20 px; inside that range the thin cells (night, 12-20 px) get more weight, halfway between natural and uniform.
- What could go wrong: repeated drones of a few sessions (S018, S024) can be memorised; Anti-UAV 20+ px boxes lose relative weight only through the others being repeated.
- Bins: size, light; target sqrt; session cap 0.4; max repeat 6.
- recipe.csv: dataset, clip, frame, repeats (every train frame, at least 1). No frame is deleted. Expanded list: rgbt-tiny/splits/v5/labels_v1/fusion/sampling/v5_sqrt_size_light/train.txt.
- Built by tools/antiuav_sampling.py. val and test were not used.
