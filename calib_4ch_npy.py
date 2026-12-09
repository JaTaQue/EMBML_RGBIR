import os
import csv
import glob
import cv2
import numpy as np

ROOT = "/home/jaime/Documents/EMBML/EMBML_RGBIR"
PAIRS_CSV = os.path.join(ROOT, "metadata", "pairs.csv")
OUT_DIR = os.path.join(ROOT, "calib_4ch_npy")
os.makedirs(OUT_DIR, exist_ok=True)

# Index all image files in the repo once so we match by `name` stem automatically
rgb_map, ir_map = {}, {}
for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
    for path in glob.glob(os.path.join(ROOT, "**", ext), recursive=True):
        lower = path.lower()
        stem = os.path.splitext(os.path.basename(path))[0]
        # Strip common _rgb / _ir suffixes if present
        clean_stem = stem.replace("_rgb", "").replace("_ir", "").replace("_thermal", "")
        if "ir" in lower or "thermal" in lower:
            ir_map[clean_stem] = path
        elif "rgb" in lower or "visible" in lower or "vis" in lower:
            rgb_map[clean_stem] = path

saved = 0
with open(PAIRS_CSV, "r", newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get("split", "").strip() != "val":
            continue
        if saved >= 200:
            break

        stem = row["name"].strip()
        rgb_path = rgb_map.get(stem)
        ir_path  = ir_map.get(stem)
        if not rgb_path or not ir_path:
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

print(f"Matched RGB stems: {len(rgb_map)}, IR stems: {len(ir_map)}")
print(f"Saved {saved} validation 4-channel calibration files to {OUT_DIR}")