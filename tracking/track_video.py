"""Track video detections and evaluate single-drone Anti-UAV clips."""
import argparse
import csv
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO


def iou(a, b):
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    area = np.maximum(0, a[2:] - a[:2]).prod() + np.maximum(0, b[2:] - b[:2]).prod()
    return float(overlap / (area - overlap)) if area > overlap else 0.0


@dataclass
class Track:
    id: int
    cls: int
    box: np.ndarray
    velocity: np.ndarray
    frame: int
    streak: int
    confirmed: bool
    confidence: float


class Tracker:
    """Associate same-class boxes by IoU or center distance with short motion prediction."""

    def __init__(self, max_gap=8, min_hits=2):
        self.tracks = {}
        self.next_id = 1
        self.max_gap = max_gap
        self.min_hits = min_hits

    def update(self, frame, detections):
        self.tracks = {k: t for k, t in self.tracks.items() if frame - t.frame <= self.max_gap + 1}
        candidates = []
        for track in self.tracks.values():
            gap = frame - track.frame
            prediction = track.box + track.velocity * gap
            for index, (cls, _, box) in enumerate(detections):
                if cls != track.cls:
                    continue
                overlap = iou(prediction, box)
                center_distance = np.linalg.norm((prediction[:2] + prediction[2:] - box[:2] - box[2:]) / 2)
                scale = max(4.0, float(np.linalg.norm(prediction[2:] - prediction[:2])))
                distance = center_distance / scale
                if overlap >= 0.15 or distance <= 0.6:
                    candidates.append((overlap + 0.2 * (1 - min(distance, 1)), track.id, index))
        matched_tracks, matched_detections = set(), set()
        for _, tid, index in sorted(candidates, reverse=True):
            if tid in matched_tracks or index in matched_detections:
                continue
            track = self.tracks[tid]
            _, confidence, box = detections[index]
            delta = frame - track.frame
            track.velocity = 0.55 * track.velocity + 0.45 * (box - track.box) / delta
            track.box, track.frame, track.confidence = box, frame, confidence
            track.streak = track.streak + 1 if delta == 1 else 1
            track.confirmed |= track.streak >= self.min_hits
            matched_tracks.add(tid)
            matched_detections.add(index)
        for index, (cls, confidence, box) in enumerate(detections):
            if index not in matched_detections:
                tid = self.next_id
                self.tracks[tid] = Track(tid, cls, box, np.zeros(4), frame, 1, self.min_hits <= 1, confidence)
                self.next_id += 1
        # A retained track can be associated on a later frame, but is not emitted
        # without an observation and does not receive credit during a dropout.
        return [t for t in self.tracks.values() if t.frame == frame and t.confirmed]


def read_truth(path):
    if path is None:
        return None
    data = json.loads(path.read_text())
    if len(data["exist"]) != len(data["gt_rect"]):
        raise ValueError(f"Annotation arrays differ in length: {path}")
    rows = []
    for exists, box in zip(data["exist"], data["gt_rect"], strict=True):
        if not exists:
            rows.append(None)
            continue
        x, y, w, h = box
        if w <= 0 or h <= 0:
            raise ValueError(f"Non-positive annotated box in {path}")
        rows.append(np.array([x, y, x + w, y + h], dtype=float))
    return rows


def segments(flags):
    end = 0
    for value, sequence in groupby(flags):
        length = sum(1 for _ in sequence)
        start, end = end, end + length
        yield value, start, end


def summarize(rows, fps, labeled):
    visible = sum(r["visible"] for r in rows) if labeled else None
    matched = sum(r["matched_id"] != "" for r in rows) if labeled else None
    detector = sum(r["detector_hit"] for r in rows) if labeled else None
    missed_runs, events, id_switches, fragments = [], [], 0, 0
    if labeled:
        visible_runs = list(segments(r["visible"] for r in rows))
        for is_visible, start, end in visible_runs:
            if not is_visible:
                continue
            ids = [r["matched_id"] for r in rows[start:end]]
            found = [i for i in ids if i != ""]
            id_switches += sum(a != b for a, b in zip(found, found[1:]))
            matched_runs = list(segments(i != "" for i in ids))
            fragments += max(0, sum(v for v, _, _ in matched_runs) - 1)
            missed_runs.extend(b - a for found, a, b in matched_runs if not found)
        for idx, (shown, start, end) in enumerate(visible_runs):
            if shown or idx == 0 or idx + 1 == len(visible_runs):
                continue
            next_end = visible_runs[idx + 1][2]
            prev_start = visible_runs[idx - 1][1]
            before = next((r["matched_id"] for r in reversed(rows[prev_start:start]) if r["matched_id"] != ""), None)
            after = next((r for r in rows[end:next_end] if r["matched_id"] != ""), None)
            events.append({"absent_frames": end - start, "return_frame": end,
                           "recovery_frames": after["frame"] - end if after else None,
                           "recovery_seconds": round((after["frame"] - end) / fps, 3) if after else None,
                           "prior_id": before, "new_id": after["matched_id"] if after else None})
    return {
        "frames": len(rows), "fps": fps, "visible_frames": visible, "detector_hits": detector,
        "tracked_hits": matched, "tracked_recall": matched/visible if visible else None,
        "within_visibility_id_switches": id_switches if labeled else None,
        "track_interruptions": fragments if labeled else None,
        "longest_visible_miss_frames": max(missed_runs, default=0) if labeled else None,
        "reappearances": events,
        "detector_alarm_frames_without_labeled_drone": sum(not r["visible"] and r["detected_drones"] > 0 for r in rows),
        "tracker_alarm_frames_without_labeled_drone": sum(not r["visible"] and r["tracked_drones"] > 0 for r in rows),
        "drone_track_ids_without_labeled_drone": sorted({
            int(tid) for r in rows if not r["visible"] for tid in r["drone_ids"].split() if tid
        })
    }


def run_clip(model, video, annotations, output, device, confidence, batch, overlay_truth):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if min(fps, width, height) <= 0:
        raise ValueError(f"Invalid video metadata: {video}")
    truth = read_truth(annotations)
    writer = cv2.VideoWriter(str(output / (video.stem + "_tracked.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output video for {video}")
    tracker = Tracker(max_gap=round(fps * 0.4), min_hits=2)
    drone = next((int(k) for k, value in model.names.items() if value == "drone"), None)
    if drone is None:
        raise ValueError("Checkpoint does not have a drone class")
    rows = []
    began = time.perf_counter()
    track_rows = []
    try:
        while True:
            batch_frames = []
            for _ in range(batch):
                ok, frame = cap.read()
                if not ok:
                    break
                batch_frames.append(frame)
            if not batch_frames:
                break
            predictions = model.predict(batch_frames, stream=True, verbose=False, save=False, rect=False,
                                        conf=confidence, iou=.70, imgsz=640, device=device)
            for image, result in zip(batch_frames, predictions, strict=True):
                index = len(rows)
                if truth is not None and index >= len(truth):
                    raise ValueError(f"More video frames than labels in {video}")
                gt = truth[index] if truth is not None else None
                coords = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.int().cpu().tolist()
                confidences = result.boxes.conf.cpu().tolist()
                detections = list(zip(classes, confidences, coords, strict=True))
                tracks = tracker.update(index, detections)
                drone_detections = [box for cls, _, box in detections if cls == drone]
                drone_tracks = [t for t in tracks if t.cls == drone]
                candidate = max(drone_tracks, key=lambda t: iou(t.box, gt), default=None) if gt is not None else None
                matched_id = candidate.id if candidate is not None and iou(candidate.box, gt) >= .5 else ""
                rows.append({"frame": index, "visible": gt is not None,
                             "detector_hit": bool(gt is not None and any(iou(box, gt) >= .5 for box in drone_detections)),
                             "detected_drones": len(drone_detections), "tracked_drones": len(drone_tracks),
                             "drone_ids": " ".join(str(t.id) for t in drone_tracks), "matched_id": matched_id})
                if overlay_truth and gt is not None:
                    x, y, x2, y2 = gt.astype(int)
                    cv2.rectangle(image, (x, y), (x2, y2), (60, 220, 60), 1)
                for t in tracks:
                    x, y, x2, y2 = t.box.astype(int)
                    track_rows.append((index, t.id, model.names[t.cls], t.confidence, *map(float, t.box)))
                    color = (0, 190, 255) if t.cls == drone else (220, 170, 55)
                    cv2.rectangle(image, (x, y), (x2, y2), color, 2)
                    cv2.putText(image, f"{model.names[t.cls]} #{t.id} {t.confidence:.2f}", (max(0, x), max(14, y-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1, cv2.LINE_AA)
                cv2.putText(image, f"Frame {index:04d} | confirmed tracks {len(tracks)}", (9, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, .46, (240,240,240), 1, cv2.LINE_AA)
                writer.write(image)
    finally:
        cap.release()
        writer.release()
    elapsed = time.perf_counter() - began
    if not rows or (truth is not None and len(rows) != len(truth)):
        raise ValueError(f"Decoded {len(rows)} frames; labels: {len(truth) if truth is not None else 'unavailable'}")
    with (output / (video.stem + "_frames.csv")).open("w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    with (output / (video.stem + "_tracks.csv")).open("w", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(("frame", "track_id", "class", "confidence", "x1", "y1", "x2", "y2"))
        csv_writer.writerows(track_rows)
    report = summarize(rows, fps, truth is not None)
    report["run_seconds"] = round(elapsed, 2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--manifest", type=Path)
    parser.add_argument("--annotations", type=Path, help="Anti-UAV JSON for a single video")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--overlay-truth", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or not 0 <= args.confidence <= 1 or (args.manifest and args.annotations):
        parser.error("Provide a positive batch size and valid confidence. Use annotations with --video only.")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.manifest:
        base = args.manifest.parent
        videos = [(v, base / v["video"], base / v["annotations"] if v["annotations"] else None)
                  for v in json.loads(args.manifest.read_text())]
    else:
        videos = [({"name": args.video.stem}, args.video, args.annotations)]
    model = YOLO(str(args.weights))
    report = {"checkpoint": str(args.weights), "device": args.device, "confidence": args.confidence,
              "matching_iou": .5, "min_confirmed_hits": 2, "association_gap_seconds": .4, "clips": []}
    for metadata, video, annotation in videos:
        clip = run_clip(model, video, annotation, args.output, args.device, args.confidence, args.batch, args.overlay_truth)
        report["clips"].append({**metadata, **clip})
        print(json.dumps(report["clips"][-1]), flush=True)
    (args.output / "tracking_metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
