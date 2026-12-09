import os
import csv
import cv2
import numpy as np

PROJECT_ROOT = "/home/jaime/Documents/EMBML/EMBML_RGBIR"
DATASET_ROOT = "/home/jaime/Documents/EMBML/UAV-CB"
PAIRS_CSV = os.path.join(PROJECT_ROOT, "metadata", "pairs.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "calib_4ch_npy")
os.makedirs(OUT_DIR, exist_ok=True)

saved = 0
with open(PAIRS_CSV, "r", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get("split", "").strip() != "val":
            continue
        if saved >= 200:
            break

        # e.g., category="building", name="building_1_000001"
        category = row["category"].strip()
        stem = row["name"].strip()

        # Insert _visible_ and _thermal_ after the category prefix
        rgb_name = stem.replace(f"{category}_", f"{category}_visible_", 1) + ".jpg"
        ir_name  = stem.replace(f"{category}_", f"{category}_thermal_", 1) + ".jpg"

        rgb_path = os.path.join(DATASET_ROOT, category, "visible", rgb_name)
        ir_path  = os.path.join(DATASET_ROOT, category, "thermal", ir_name)

        if not (os.path.exists(rgb_path) and os.path.exists(ir_path)):
            continue

        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        ir  = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
        if rgb is None or ir is None:
            continue

        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (640, 640))
        ir  = cv2.resize(ir, (640, 640))[..., None]  # (640, 640, 1)

        img_4ch = np.concatenate([rgb, ir], axis=-1).astype(np.uint8)  # (640, 640, 4)
        np.save(os.path.join(OUT_DIR, f"calib_{saved:04d}.npy"), img_4ch)
        saved += 1

print(f"Saved {saved} 4-channel calibration files to {OUT_DIR}")
