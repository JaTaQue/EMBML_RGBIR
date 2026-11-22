import json
from collections import defaultdict
from pathlib import Path
import pandas as pd
import yaml

# Paths on your Raspberry Pi 5
BASE_DIR = Path("/home/group6/Documents/group_6_RGBIR_2026")
IMAGES_ROOT = BASE_DIR / "images"
ASSIGNMENT_CSV = BASE_DIR / "EMBML_RGBIR" / "splits" / "v3" / "assignment.csv"
COCO_JSON = BASE_DIR / "annotations_coco" / "instances_00_test2017.json"  # Check filename from `find`
MODALITY = "00"  # "00" = RGB, "01" = IR

OUT_DIR = BASE_DIR / "EMBML_RGBIR" / "data_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ASSIGNMENT_CSV)
test_clips = sorted(df[(df["dataset"] == "rgbt") & (df["split"] == "test")]["clip"].tolist())

# Load COCO annotations
with open(COCO_JSON, "r") as f:
    coco = json.load(f)

categories = sorted(coco["categories"], key=lambda c: c["id"])
cat_to_idx = {c["id"]: i for i, c in enumerate(categories)}
yolo_names = {i: c["name"] for i, c in enumerate(categories)}

img_meta = {img["id"]: img for img in coco["images"]}
anns_by_img = defaultdict(list)
for ann in coco["annotations"]:
    if ann.get("iscrowd", 0) == 0:
        anns_by_img[ann["image_id"]].append(ann)

coco_lookup = {}
for img_id, meta in img_meta.items():
    parts = Path(meta["file_name"]).parts
    clip_name = next((p for p in parts if p.startswith("DJI_")), None)
    if clip_name:
        coco_lookup[(clip_name, Path(meta["file_name"]).name)] = (img_id, meta["width"], meta["height"])

# Ultralytics maps .../images/DJI_XXXX_X/00/img.jpg -> .../labels/DJI_XXXX_X/00/img.txt automatically
test_image_paths = []
for clip in test_clips:
    clip_img_dir = IMAGES_ROOT / clip / MODALITY
    if not clip_img_dir.is_dir():
        print(f"[WARN] Missing clip folder: {clip_img_dir}")
        continue

    clip_lbl_dir = BASE_DIR / "labels" / clip / MODALITY
    clip_lbl_dir.mkdir(parents=True, exist_ok=True)

    for img_path in sorted(clip_img_dir.glob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        test_image_paths.append(str(img_path) + "\n")

        yolo_lines = []
        key = (clip, img_path.name)
        if key in coco_lookup:
            img_id, w_img, h_img = coco_lookup[key]
            for ann in anns_by_img[img_id]:
                x, y, bw, bh = ann["bbox"]
                cls_id = cat_to_idx[ann["category_id"]]
                cx = max(0.0, min(1.0, (x + bw / 2.0) / w_img))
                cy = max(0.0, min(1.0, (y + bh / 2.0) / h_img))
                nw = max(0.0, min(1.0, bw / w_img))
                nh = max(0.0, min(1.0, bh / h_img))
                yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        (clip_lbl_dir / f"{img_path.stem}.txt").write_text("".join(yolo_lines))

test_txt = OUT_DIR / "test_rgb.txt"
test_txt.write_text("".join(test_image_paths))

yaml_path = OUT_DIR / "test_rgb.yaml"
with open(yaml_path, "w") as f:
    yaml.safe_dump(
        {
            "train": str(test_txt),
            "val": str(test_txt),
            "test": str(test_txt),
            "names": yolo_names,
        },
        f,
        sort_keys=False,
    )

print(f"Created {yaml_path} referencing {len(test_image_paths)} RGB frames across {len(test_clips)} test clips.")
print(f"Class mapping: {yolo_names}")
