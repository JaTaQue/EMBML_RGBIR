"""Score confirmed track boxes against Svanström frame annotations."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def overlap(a, b):
    area = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - area
    return float(area / union) if union > 0 else 0.0


def score(labels, tracks, target, source_id, width, height, normalizer):
    all_tracks = Counter()
    by_frame = defaultdict(list)
    for row in tracks:
        all_tracks[row["class"]] += 1
        if row["class"] == target:
            by_frame[int(row["frame"])].append(
                (int(row["track_id"]), np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")]))
            )
    support = matched = frames_with_boxes = matched_frames = 0
    matched_ids = set()
    for i, frame in enumerate(labels):
        truth = [np.array(normalizer(box, width, height)[1]) for cls, box in frame if cls == source_id]
        preds = by_frame[i]
        support += len(truth)
        frames_with_boxes += bool(truth)
        candidates = sorted(((overlap(gt, box), g, p) for g, gt in enumerate(truth)
                             for p, (_, box) in enumerate(preds)), reverse=True)
        gt_used, pred_used = set(), set()
        for value, g, p in candidates:
            if value < .50:
                break
            if g in gt_used or p in pred_used:
                continue
            gt_used.add(g)
            pred_used.add(p)
            matched_ids.add(preds[p][0])
        matched += len(gt_used)
        matched_frames += bool(gt_used)
    return {
        "frames": len(labels), "labeled_frames": frames_with_boxes, "labeled_boxes": support,
        "matched_track_boxes": matched, "matched_box_recall": matched/support,
        "frames_with_matched_track": matched_frames, "confirmed_box_count_by_predicted_class": all_tracks,
        "track_ids_with_any_match": sorted(matched_ids),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local Svanström Data directory")
    parser.add_argument("--decoder-project", type=Path, required=True)
    parser.add_argument("--tracking", type=Path, required=True, help="Tracker output directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.decoder_project.resolve()))
    from prepare_dataset import read_annotations, normalize_box

    manifest = json.loads((args.tracking / "tracking_metrics.json").read_text())
    output = {"overlap_iou": .5, "ground_truth_has_persistent_ids": False, "clips": []}
    for clip in manifest["clips"]:
        parts = clip["clip"].split("_")
        if len(parts) != 3 or parts[0] not in ("V", "IR") or parts[1] not in ("BIRD", "AIRPLANE"):
            continue
        sensor, category, _ = parts
        target = category.lower()
        base = args.data / f"Video_{sensor}" / clip["clip"]
        cap = cv2.VideoCapture(str(base.with_suffix(".mp4")))
        width, height = [int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
        cap.release()
        if min(width, height) <= 0:
            raise ValueError(f"Unable to read clip dimensions for {base}")
        annotations = read_annotations(base.with_name(base.name + "_LABELS.mat"))
        if len(annotations) != clip["frames"]:
            raise ValueError(f"Frame count mismatch for {base}")
        with (args.tracking / f"{clip['name']}_tracks.csv").open(newline="") as stream:
            tracks = list(csv.DictReader(stream))
        summary = score(annotations, tracks, target, 1 if target == "bird" else 0, width, height, normalize_box)
        output["clips"].append({"clip": clip["clip"], "class": target,
                                "modality": "rgb" if sensor == "V" else "thermal", **summary})
    if not output["clips"]:
        raise ValueError("No Svanström bird or airplane clips found in tracker output.")
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
