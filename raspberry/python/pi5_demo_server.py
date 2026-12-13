#!/usr/bin/env python3
"""
Interactive Presentation Demo Server for Raspberry Pi 5 + Hailo-8 (RGB+IR Drone Detection & Tracking).

Serves a dark-mode live web dashboard at http://<PI_IP>:5000 with zero extra dependencies
(uses Python stdlib http.server + OpenCV + existing Hailo4ChFusionRunner).

Three live modes switchable from the browser:
  1. uavcb_inspect : Side-by-side RGB + colorized Thermal on UAV-CB test pairs with
                     4x zoomed drone crop, Play/Pause/Prev/Next, category filter, and
                     decoupled display pacing (shows true Hailo-8 inference speed).
  2. uavcb_pan     : Simulated smooth camera pan across real UAV-CB RGB+IR pairs with
                     live 4-Ch Hailo-8 inference + ByteTrack (persist=True) + motion trails.
  3. rgbt_seq      : Continuous real RGB+IR video sequence from RGBT-Tiny (e.g. DJI_0155_2)
                     with live ByteTrack (persist=True) + motion trails + zoom crop.
"""

import argparse
import csv
import json
import math
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import psutil
import yaml
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

# Allow importing Hailo4ChFusionRunner and get_pi_temp from sibling script
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pi5_eval_pipeline_UAVCB import (  # noqa: E402
    Hailo4ChFusionRunner,
    auto_locate_hailo_model_dir,
    get_pi_temp,
)


# ---------------------------------------------------------------------------
# 1. LIVE TELEMETRY SAMPLER (Pi 5 CPU, RAM, SoC Temp)
# ---------------------------------------------------------------------------
class LiveTelemetry:
    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.proc = psutil.Process()
        self.lock = threading.Lock()
        self.cpu_pct = 0.0
        self.ram_mb = 0.0
        self.temp_c = -1.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            cpu = psutil.cpu_percent(interval=self.interval)
            ram = self.proc.memory_info().rss / (1024.0 * 1024.0)
            temp = get_pi_temp()
            with self.lock:
                self.cpu_pct = round(float(cpu), 1)
                self.ram_mb = round(float(ram), 1)
                self.temp_c = round(float(temp), 1) if temp > 0 else -1.0

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "cpu_pct": self.cpu_pct,
                "ram_mb": self.ram_mb,
                "temp_c": self.temp_c,
            }


# ---------------------------------------------------------------------------
# 2. DATA LOADERS (UAV-CB pairs + RGBT-Tiny paired sequence)
# ---------------------------------------------------------------------------
def load_uavcb_samples(
    source_root: Path,
    pairs_csv: Path,
    assignment_csv: Path | None,
    split: str = "test",
) -> list[dict]:
    samples = []
    if not (source_root.is_dir() and pairs_csv.is_file()):
        return samples

    allowed_clips = None
    if assignment_csv and assignment_csv.is_file():
        allowed_clips = set()
        with open(assignment_csv, "r", newline="") as af:
            for row in csv.DictReader(af):
                if row.get("split", "").strip() == split:
                    allowed_clips.add(row["clip"].strip())

    with open(pairs_csv, "r", newline="") as pf:
        for row in csv.DictReader(pf):
            stem = row["name"].strip()
            row_split = row.get("split", "").strip()
            if allowed_clips is not None:
                if stem not in allowed_clips:
                    continue
            elif row_split != split:
                continue

            cat = row["category"].strip()
            rgb_name = stem.replace(f"{cat}_", f"{cat}_visible_", 1) + ".jpg"
            ir_name = stem.replace(f"{cat}_", f"{cat}_thermal_", 1) + ".jpg"
            rgb_path = source_root / cat / "visible" / rgb_name
            ir_path = source_root / cat / "thermal" / ir_name
            if not (rgb_path.is_file() and ir_path.is_file()):
                continue

            xc = float(row["ir_xc"])
            yc = float(row["ir_yc"])
            bw = float(row["ir_w"])
            bh = float(row["ir_h"])
            ir_gt = [xc - bw / 2.0, yc - bh / 2.0, xc + bw / 2.0, yc + bh / 2.0]

            rgb_gt = ir_gt
            try:
                rxc = float(row["rgb_xc"])
                ryc = float(row["rgb_yc"])
                rbw = float(row["rgb_w"])
                rbh = float(row["rgb_h"])
                if rbw > 0 and rbh > 0:
                    rgb_gt = [rxc - rbw / 2.0, ryc - rbh / 2.0, rxc + rbw / 2.0, ryc + rbh / 2.0]
            except (KeyError, ValueError):
                pass

            samples.append(
                {
                    "name": stem,
                    "category": cat,
                    "rgb_path": str(rgb_path),
                    "ir_path": str(ir_path),
                    "gt_ir": ir_gt,
                    "gt_rgb": rgb_gt,
                    "size_px": float(row.get("size_px", max(bw, bh))),
                }
            )
    return samples


def load_rgbt_sequence(seq_dir: Path | None) -> list[dict]:
    """Loads paired 00/ (RGB) and 01/ (IR) frames from an RGBT-Tiny sequence folder."""
    frames = []
    if not seq_dir or not seq_dir.is_dir():
        return frames
    rgb_dir = seq_dir / "00"
    ir_dir = seq_dir / "01"
    if not rgb_dir.is_dir():
        return frames

    # Optional YOLO labels directory: replace '/images/' with '/labels/'
    label_dir = None
    parts = list(rgb_dir.parts)
    if "images" in parts:
        idx = parts.index("images")
        cand = Path(*parts[:idx], "labels", *parts[idx + 1 :])
        if cand.is_dir():
            label_dir = cand

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    rgb_files = sorted([f for f in rgb_dir.iterdir() if f.suffix.lower() in exts])
    for rf in rgb_files:
        ir_f = ir_dir / rf.name if ir_dir.is_dir() else None
        if ir_f is not None and not ir_f.is_file():
            ir_f = None
        lbl_f = (label_dir / f"{rf.stem}.txt") if label_dir is not None else None
        if lbl_f is not None and not lbl_f.is_file():
            lbl_f = None
        frames.append(
            {
                "name": f"{seq_dir.name}/{rf.stem}",
                "rgb_path": str(rf),
                "ir_path": str(ir_f) if ir_f else None,
                "label_path": str(lbl_f) if lbl_f else None,
            }
        )
    return frames


def parse_yolo_drone_gt(label_path: str | None, w: int, h: int, drone_cls: int = 5) -> list[list[float]]:
    boxes = []
    if not label_path:
        return boxes
    try:
        for line in Path(label_path).read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            if cls_id != drone_cls:
                continue
            xc, yc, bw, bh = map(float, parts[1:5])
            boxes.append([(xc - bw / 2.0) * w, (yc - bh / 2.0) * h, (xc + bw / 2.0) * w, (yc + bh / 2.0) * h])
    except Exception:
        pass
    return boxes


# ---------------------------------------------------------------------------
# 3. DRAWING HELPERS (Side-by-side RGB + Thermal + 4x Zoom Inset + Trails)
# ---------------------------------------------------------------------------
def draw_zoom_inset(
    canvas: np.ndarray,
    src_img: np.ndarray,
    box_xyxy: list[float] | np.ndarray,
    corner: str = "bl",
    inset_size: int = 148,
    label: str = "4x ZOOM",
    border_color: tuple[int, int, int] = (0, 255, 128),
):
    h, w = src_img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = max(x2 - x1, 16.0)
    bh = max(y2 - y1, 16.0)
    half = max(bw, bh) * 1.6
    half = max(half, 28.0)

    cx1 = int(max(0, round(cx - half)))
    cy1 = int(max(0, round(cy - half)))
    cx2 = int(min(w, round(cx + half)))
    cy2 = int(min(h, round(cy + half)))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return

    crop = src_img[cy1:cy2, cx1:cx2]
    zoomed = cv2.resize(crop, (inset_size, inset_size), interpolation=cv2.INTER_CUBIC)

    # Draw box inside zoomed inset
    zx1 = int(np.clip((x1 - cx1) * inset_size / max(cx2 - cx1, 1), 0, inset_size - 1))
    zy1 = int(np.clip((y1 - cy1) * inset_size / max(cy2 - cy1, 1), 0, inset_size - 1))
    zx2 = int(np.clip((x2 - cx1) * inset_size / max(cx2 - cx1, 1), 0, inset_size - 1))
    zy2 = int(np.clip((y2 - cy1) * inset_size / max(cy2 - cy1, 1), 0, inset_size - 1))
    cv2.rectangle(zoomed, (zx1, zy1), (zx2, zy2), border_color, 2)
    cv2.rectangle(zoomed, (0, 0), (inset_size - 1, inset_size - 1), border_color, 2)
    cv2.rectangle(zoomed, (0, 0), (inset_size, 20), (15, 18, 24), -1)
    cv2.putText(zoomed, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, border_color, 1, cv2.LINE_AA)

    ch, cw = canvas.shape[:2]
    pad = 10
    if corner == "bl":
        ox, oy = pad, ch - inset_size - pad
    elif corner == "br":
        ox, oy = cw - inset_size - pad, ch - inset_size - pad
    elif corner == "tr":
        ox, oy = cw - inset_size - pad, pad + 34
    else:
        ox, oy = pad, pad + 34

    if ox >= 0 and oy >= 0 and ox + inset_size <= cw and oy + inset_size <= ch:
        canvas[oy : oy + inset_size, ox : ox + inset_size] = zoomed


def draw_panel_header(img: np.ndarray, title: str, subtitle: str = ""):
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 34), (14, 18, 26), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
    cv2.putText(img, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 246, 252), 2, cv2.LINE_AA)
    if subtitle:
        (tw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(
            img,
            subtitle,
            (img.shape[1] - tw - 10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (160, 210, 255),
            1,
            cv2.LINE_AA,
        )


def render_side_by_side(
    rgb_bgr: np.ndarray,
    ir_gray: np.ndarray | None,
    xyxy: np.ndarray,
    confs: np.ndarray,
    ids: np.ndarray,
    gt_boxes_ir: list[list[float]] | None = None,
    gt_boxes_rgb: list[list[float]] | None = None,
    trails: dict[int, deque] | None = None,
    show_gt: bool = True,
    show_zoom: bool = True,
    mode_tag: str = "",
    frame_label: str = "",
) -> np.ndarray:
    panel_w, panel_h = 640, 512

    if ir_gray is None:
        ir_gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
    ir_h, ir_w = ir_gray.shape[:2]

    rgb_panel_raw = cv2.resize(rgb_bgr, (panel_w, panel_h))
    ir_resized = cv2.resize(ir_gray, (panel_w, panel_h))
    ir_panel_raw = cv2.applyColorMap(ir_resized, cv2.COLORMAP_INFERNO)

    rgb_panel = rgb_panel_raw.copy()
    ir_panel = ir_panel_raw.copy()

    sx = panel_w / float(ir_w)
    sy = panel_h / float(ir_h)

    # Draw trajectory trails first (behind boxes)
    if trails:
        for tid, pts in trails.items():
            if len(pts) < 2:
                continue
            pts_list = list(pts)
            for i in range(1, len(pts_list)):
                p1 = (int(pts_list[i - 1][0] * sx), int(pts_list[i - 1][1] * sy))
                p2 = (int(pts_list[i][0] * sx), int(pts_list[i][1] * sy))
                alpha = i / float(len(pts_list))
                color = (0, int(180 + 75 * alpha), int(255 * (1.0 - 0.5 * alpha)))
                thickness = 2 if alpha > 0.5 else 1
                cv2.line(rgb_panel, p1, p2, color, thickness, cv2.LINE_AA)
                cv2.line(ir_panel, p1, p2, color, thickness, cv2.LINE_AA)

    # Draw Ground Truth boxes (Blue/Cyan)
    if show_gt:
        for box in (gt_boxes_rgb or []):
            gx1, gy1, gx2, gy2 = int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)
            cv2.rectangle(rgb_panel, (gx1, gy1), (gx2, gy2), (255, 160, 40), 2)
        for box in (gt_boxes_ir or []):
            gx1, gy1, gx2, gy2 = int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)
            cv2.rectangle(ir_panel, (gx1, gy1), (gx2, gy2), (255, 160, 40), 2)

    # Draw Predictions / Tracks (Bright Green)
    best_box_scaled = None
    best_score = -1.0
    for (x1, y1, x2, y2), conf, tid in zip(xyxy, confs, ids):
        dx1, dy1, dx2, dy2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
        if conf > best_score:
            best_score = float(conf)
            best_box_scaled = [dx1, dy1, dx2, dy2]

        tag = f"UAV #{tid} {conf:.2f}" if tid >= 0 else f"UAV {conf:.2f}"
        for panel in (rgb_panel, ir_panel):
            cv2.rectangle(panel, (dx1, dy1), (dx2, dy2), (0, 255, 100), 2)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            ty = max(dy1 - 6, th + 38)
            cv2.rectangle(panel, (dx1, ty - th - 4), (dx1 + tw + 6, ty + 3), (12, 22, 16), -1)
            cv2.putText(panel, tag, (dx1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 100), 2, cv2.LINE_AA)

    # 4x Zoomed Drone Inset (centered on top prediction, or GT if missed)
    if show_zoom:
        zoom_box = best_box_scaled
        zoom_color = (0, 255, 100)
        zoom_lbl = "4x DET CROP"
        if zoom_box is None and show_gt and gt_boxes_ir:
            g = gt_boxes_ir[0]
            zoom_box = [g[0] * sx, g[1] * sy, g[2] * sx, g[3] * sy]
            zoom_color = (255, 160, 40)
            zoom_lbl = "4x GT CROP"
        if zoom_box is not None:
            draw_zoom_inset(rgb_panel, rgb_panel_raw, zoom_box, corner="bl", label=zoom_lbl, border_color=zoom_color)
            draw_zoom_inset(ir_panel, ir_panel_raw, zoom_box, corner="br", label=zoom_lbl, border_color=zoom_color)

    draw_panel_header(rgb_panel, "RGB (Visible)", frame_label)
    draw_panel_header(ir_panel, "Thermal IR (Inferno)", mode_tag)

    divider = np.full((panel_h, 4, 3), (40, 48, 60), dtype=np.uint8)
    return np.hstack([rgb_panel, divider, ir_panel])


# ---------------------------------------------------------------------------
# 4. DEMO ENGINE (Background inference loop + state machine)
# ---------------------------------------------------------------------------
class DemoEngine:
    def __init__(
        self,
        model_dir: str,
        uavcb_samples: list[dict],
        rgbt_frames: list[dict],
        imgsz: int = 640,
        conf: float = 0.25,
    ):
        self.model_dir = model_dir
        self.imgsz = imgsz
        self.uavcb_all = uavcb_samples
        self.rgbt_frames = rgbt_frames

        # Load model (4-Ch Hailo HEF or 3-Ch Ultralytics/Hailo)
        model_path = Path(model_dir)
        self.channels = 3
        if model_path.is_dir():
            hef_file = next(model_path.glob("*.hef"))
            self.model_name = model_path.name
            meta_file = model_path / "metadata.yaml"
            if meta_file.is_file():
                meta = yaml.safe_load(meta_file.read_text()) or {}
                self.channels = int(meta.get("channels", 3))
        else:
            hef_file = model_path
            self.model_name = model_path.name

        self.use_4ch_hailo = self.channels == 4 and hef_file.suffix.lower() == ".hef"
        print(f"[DEMO] Loading model: {model_dir} (channels={self.channels}, 4ch_hailo={self.use_4ch_hailo})")

        if self.use_4ch_hailo:
            self.fusion_runner = Hailo4ChFusionRunner(hef_file, imgsz=imgsz, conf=conf)
            self.yolo_model = None
            # Warmup
            w_rgb = np.zeros((512, 640, 3), dtype=np.uint8)
            w_ir = np.zeros((512, 640), dtype=np.uint8)
            for _ in range(10):
                self.fusion_runner.infer_and_track(w_rgb, w_ir, persist=False)
        else:
            self.fusion_runner = None
            self.yolo_model = YOLO(model_dir, task="detect")

        self.telemetry = LiveTelemetry(interval=0.5)
        self.telemetry.start()

        # Shared mutable state
        self.lock = threading.Lock()
        self.mode = "uavcb_inspect" if self.uavcb_all else ("rgbt_seq" if self.rgbt_frames else "uavcb_inspect")
        self.playing = True
        self.category = "all"
        self.display_fps = 1.0  # for uavcb_inspect pacing (0 = max speed)
        self.video_fps = 18.0   # for uavcb_pan and rgbt_seq pacing (0 = max speed)
        self.conf = conf
        self.show_gt = True
        self.show_zoom = True

        self.uavcb_filtered = list(self.uavcb_all)
        self.uavcb_idx = 0
        self.rgbt_idx = 0
        self.pan_step = 0
        self.pan_cached_idx = -1
        self.pan_cached_rgb = None
        self.pan_cached_ir = None
        self.pan_cached_sample = None

        self.step_request = 0  # -1 = prev, +1 = next
        self.force_refresh = True

        self.trails: dict[int, deque] = {}
        self.last_jpeg: bytes | None = None
        self.jpeg_lock = threading.Lock()

        self.metrics = {
            "mode": self.mode,
            "model_name": self.model_name,
            "channels": self.channels,
            "frame_name": "-",
            "frame_idx": 0,
            "total_frames": len(self.uavcb_filtered),
            "category": self.category,
            "detections": 0,
            "active_tracks": 0,
            "top_conf": 0.0,
            "infer_ms": 0.0,
            "e2e_ms": 0.0,
            "capable_fps": 0.0,
            "display_fps": self.display_fps,
            "video_fps": self.video_fps,
            "conf": self.conf,
            "playing": self.playing,
            "show_gt": self.show_gt,
            "show_zoom": self.show_zoom,
            "has_uavcb": len(self.uavcb_all) > 0,
            "has_rgbt": len(self.rgbt_frames) > 0,
            "rgbt_count": len(self.rgbt_frames),
            "uavcb_count": len(self.uavcb_all),
        }

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _reset_tracker(self):
        self.trails.clear()
        if self.fusion_runner is not None:
            tracker_args = SimpleNamespace(
                track_high_thresh=max(self.conf, 0.20),
                track_low_thresh=0.10,
                new_track_thresh=max(self.conf, 0.20),
                track_buffer=30,
                match_thresh=0.80,
                fuse_score=True,
                frame_rate=18,
            )
            self.fusion_runner.tracker = BYTETracker(tracker_args)

    def _apply_category_locked(self, cat: str):
        self.category = cat
        if cat == "all":
            self.uavcb_filtered = list(self.uavcb_all)
        else:
            self.uavcb_filtered = [s for s in self.uavcb_all if s["category"] == cat]
            if not self.uavcb_filtered:
                self.uavcb_filtered = list(self.uavcb_all)
        self.uavcb_idx = 0
        self.pan_cached_idx = -1
        self.pan_step = 0

    def update_control(self, params: dict) -> dict:
        with self.lock:
            if "mode" in params and params["mode"] in ("uavcb_inspect", "uavcb_pan", "rgbt_seq"):
                new_mode = params["mode"]
                if new_mode == "rgbt_seq" and not self.rgbt_frames:
                    pass
                elif new_mode in ("uavcb_inspect", "uavcb_pan") and not self.uavcb_all:
                    pass
                elif new_mode != self.mode:
                    self.mode = new_mode
                    self.pan_step = 0
                    self._reset_tracker()
                    self.force_refresh = True

            if "playing" in params:
                self.playing = bool(params["playing"])
                self.force_refresh = True

            if "toggle_play" in params:
                self.playing = not self.playing
                self.force_refresh = True

            if "step" in params:
                self.playing = False
                self.step_request = int(params["step"])
                self.force_refresh = True

            if "next_scene" in params:
                if self.uavcb_filtered:
                    self.uavcb_idx = (self.uavcb_idx + 1) % len(self.uavcb_filtered)
                self.pan_cached_idx = -1
                self.pan_step = 0
                self._reset_tracker()
                self.force_refresh = True

            if "category" in params:
                self._apply_category_locked(str(params["category"]))
                self._reset_tracker()
                self.force_refresh = True

            if "display_fps" in params:
                self.display_fps = max(0.0, float(params["display_fps"]))

            if "video_fps" in params:
                self.video_fps = max(0.0, float(params["video_fps"]))

            if "conf" in params:
                self.conf = float(np.clip(float(params["conf"]), 0.05, 0.90))
                if self.fusion_runner is not None:
                    self.fusion_runner.conf = self.conf
                self.force_refresh = True

            if "show_gt" in params:
                self.show_gt = bool(params["show_gt"])
                self.force_refresh = True

            if "show_zoom" in params:
                self.show_zoom = bool(params["show_zoom"])
                self.force_refresh = True

            if "reset_seq" in params:
                self.rgbt_idx = 0
                self.pan_step = 0
                self._reset_tracker()
                self.force_refresh = True

        return self.get_status()

    def get_status(self) -> dict:
        sys_t = self.telemetry.snapshot()
        with self.lock:
            out = dict(self.metrics)
            out["mode"] = self.mode
            out["playing"] = self.playing
            out["category"] = self.category
            out["display_fps"] = self.display_fps
            out["video_fps"] = self.video_fps
            out["conf"] = round(self.conf, 2)
            out["show_gt"] = self.show_gt
            out["show_zoom"] = self.show_zoom
        out.update(sys_t)
        return out

    def _infer(self, rgb_bgr: np.ndarray, ir_gray: np.ndarray | None, persist: bool):
        t0 = time.perf_counter()
        if self.use_4ch_hailo:
            xyxy, confs, ids, speed = self.fusion_runner.infer_and_track(rgb_bgr, ir_gray, persist=persist)
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            infer_ms = float(speed["inference"])
            return xyxy, confs, ids, infer_ms, e2e_ms
        else:
            if persist:
                results = self.yolo_model.track(
                    rgb_bgr, imgsz=self.imgsz, conf=self.conf, persist=True, tracker="bytetrack.yaml", verbose=False
                )
            else:
                results = self.yolo_model.predict(rgb_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            r = results[0]
            infer_ms = float(r.speed.get("inference", e2e_ms)) if getattr(r, "speed", None) else e2e_ms
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                confs = r.boxes.conf.cpu().numpy().astype(np.float32)
                ids = r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else np.full(len(xyxy), -1, dtype=int)
            else:
                xyxy = np.empty((0, 4), dtype=np.float32)
                confs = np.empty((0,), dtype=np.float32)
                ids = np.empty((0,), dtype=int)
            return xyxy, confs, ids, infer_ms, e2e_ms

    def _update_trails(self, xyxy: np.ndarray, ids: np.ndarray):
        seen = set()
        for (x1, y1, x2, y2), tid in zip(xyxy, ids):
            if tid < 0:
                continue
            tid_int = int(tid)
            seen.add(tid_int)
            cx = (float(x1) + float(x2)) / 2.0
            cy = (float(y1) + float(y2)) / 2.0
            if tid_int not in self.trails:
                self.trails[tid_int] = deque(maxlen=45)
            self.trails[tid_int].append((cx, cy))
        # Prune stale trails if too many
        if len(self.trails) > 12:
            for k in list(self.trails.keys()):
                if k not in seen:
                    del self.trails[k]

    def _compute_pan_crop(self, rgb_640: np.ndarray, ir_640: np.ndarray, sample: dict, step: int):
        """
        Smoothly pans a 512x410 virtual camera viewport across the 640x512 RGB+IR pair
        while keeping the drone inside the viewport so ByteTrack tracks it continuously.
        """
        h, w = 512, 640
        cw, ch = 512, 410
        max_x = w - cw  # 128
        max_y = h - ch  # 102

        gx1, gy1, gx2, gy2 = sample["gt_ir"]
        dcx = (gx1 + gx2) / 2.0
        dcy = (gy1 + gy2) / 2.0

        # Clamp allowable viewport origin so drone stays at least 36px inside crop
        margin = 36.0
        min_ox = max(0.0, min(max_x, dcx + margin - cw))
        max_ox = max(min_ox, min(float(max_x), dcx - margin))
        min_oy = max(0.0, min(max_y, dcy + margin - ch))
        max_oy = max(min_oy, min(float(max_y), dcy - margin))

        # Smooth Lissajous camera motion (~160 steps per full cycle)
        t = step * 0.045
        fx = 0.5 + 0.5 * math.sin(t)
        fy = 0.5 + 0.5 * math.sin(t * 0.7 + 1.1)
        ox = int(round(min_ox + fx * (max_ox - min_ox)))
        oy = int(round(min_oy + fy * (max_oy - min_oy)))

        rgb_crop = rgb_640[oy : oy + ch, ox : ox + cw]
        ir_crop = ir_640[oy : oy + ch, ox : ox + cw]

        # Shift GT into crop coords
        gt_ir_shifted = [gx1 - ox, gy1 - oy, gx2 - ox, gy2 - oy]
        rgx1, rgy1, rgx2, rgy2 = sample["gt_rgb"]
        gt_rgb_shifted = [rgx1 - ox, rgy1 - oy, rgx2 - ox, rgy2 - oy]

        return rgb_crop, ir_crop, gt_ir_shifted, gt_rgb_shifted

    def _publish_frame(self, canvas: np.ndarray):
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            with self.jpeg_lock:
                self.last_jpeg = buf.tobytes()

    def _run_loop(self):
        last_advance_t = 0.0

        while not self._stop.is_set():
          try:
            with self.lock:
                mode = self.mode
                playing = self.playing
                step_req = self.step_request
                self.step_request = 0
                force_refresh = self.force_refresh
                self.force_refresh = False
                display_fps = self.display_fps
                video_fps = self.video_fps
                show_gt = self.show_gt
                show_zoom = self.show_zoom
                uavcb_list = self.uavcb_filtered
                uavcb_idx = self.uavcb_idx
                rgbt_idx = self.rgbt_idx

            now = time.perf_counter()

            # ---------------------------------------------------------------
            # MODE 1: UAV-CB RGB+IR FUSION INSPECTOR
            # ---------------------------------------------------------------
            if mode == "uavcb_inspect":
                if not uavcb_list:
                    time.sleep(0.1)
                    continue

                interval = (1.0 / display_fps) if display_fps > 0 else 0.0
                should_advance = playing and (now - last_advance_t >= interval)

                if step_req != 0:
                    uavcb_idx = (uavcb_idx + step_req) % len(uavcb_list)
                    with self.lock:
                        self.uavcb_idx = uavcb_idx
                    force_refresh = True
                elif should_advance and not force_refresh:
                    uavcb_idx = (uavcb_idx + 1) % len(uavcb_list)
                    with self.lock:
                        self.uavcb_idx = uavcb_idx
                    last_advance_t = now
                    force_refresh = True

                if not force_refresh:
                    time.sleep(0.03)
                    continue

                last_advance_t = time.perf_counter()
                sample = uavcb_list[uavcb_idx]
                rgb_bgr = cv2.imread(sample["rgb_path"], cv2.IMREAD_COLOR)
                ir_gray = cv2.imread(sample["ir_path"], cv2.IMREAD_GRAYSCALE)
                if rgb_bgr is None or ir_gray is None:
                    time.sleep(0.05)
                    continue

                xyxy, confs, ids, infer_ms, e2e_ms = self._infer(rgb_bgr, ir_gray, persist=False)
                canvas = render_side_by_side(
                    rgb_bgr,
                    ir_gray,
                    xyxy,
                    confs,
                    ids,
                    gt_boxes_ir=[sample["gt_ir"]],
                    gt_boxes_rgb=[sample["gt_rgb"]],
                    trails=None,
                    show_gt=show_gt,
                    show_zoom=show_zoom,
                    mode_tag=f"UAV-CB Inspector | {sample['category']}",
                    frame_label=f"{sample['name']} ({uavcb_idx + 1}/{len(uavcb_list)})",
                )
                self._publish_frame(canvas)

                with self.lock:
                    self.metrics.update(
                        {
                            "frame_name": sample["name"],
                            "frame_idx": uavcb_idx + 1,
                            "total_frames": len(uavcb_list),
                            "detections": int(len(xyxy)),
                            "active_tracks": 0,
                            "top_conf": round(float(np.max(confs)), 3) if len(confs) else 0.0,
                            "infer_ms": round(infer_ms, 2),
                            "e2e_ms": round(e2e_ms, 2),
                            "capable_fps": round(1000.0 / max(e2e_ms, 0.1), 1),
                        }
                    )

            # ---------------------------------------------------------------
            # MODE 2: UAV-CB SIMULATED CAMERA PAN + LIVE BYTETRACK
            # ---------------------------------------------------------------
            elif mode == "uavcb_pan":
                if not uavcb_list:
                    time.sleep(0.1)
                    continue

                if not playing and step_req == 0 and not force_refresh:
                    time.sleep(0.03)
                    continue

                t_frame0 = time.perf_counter()

                # Load/cache base 640x512 RGB+IR pair
                if self.pan_cached_idx != uavcb_idx or self.pan_cached_rgb is None:
                    sample = uavcb_list[uavcb_idx % len(uavcb_list)]
                    rgb_raw = cv2.imread(sample["rgb_path"], cv2.IMREAD_COLOR)
                    ir_raw = cv2.imread(sample["ir_path"], cv2.IMREAD_GRAYSCALE)
                    if rgb_raw is None or ir_raw is None:
                        time.sleep(0.05)
                        continue
                    self.pan_cached_rgb = cv2.resize(rgb_raw, (640, 512))
                    self.pan_cached_ir = cv2.resize(ir_raw, (640, 512))
                    self.pan_cached_sample = sample
                    self.pan_cached_idx = uavcb_idx

                if playing or step_req != 0:
                    self.pan_step += step_req if step_req != 0 else 1

                rgb_crop, ir_crop, gt_ir_s, gt_rgb_s = self._compute_pan_crop(
                    self.pan_cached_rgb, self.pan_cached_ir, self.pan_cached_sample, self.pan_step
                )

                xyxy, confs, ids, infer_ms, e2e_ms = self._infer(rgb_crop, ir_crop, persist=True)
                self._update_trails(xyxy, ids)

                canvas = render_side_by_side(
                    rgb_crop,
                    ir_crop,
                    xyxy,
                    confs,
                    ids,
                    gt_boxes_ir=[gt_ir_s],
                    gt_boxes_rgb=[gt_rgb_s],
                    trails=self.trails,
                    show_gt=show_gt,
                    show_zoom=show_zoom,
                    mode_tag=f"Simulated Pan + ByteTrack | {self.pan_cached_sample['category']}",
                    frame_label=f"{self.pan_cached_sample['name']} | pan #{self.pan_step}",
                )
                self._publish_frame(canvas)

                active_ids = len([t for t in ids if t >= 0])
                with self.lock:
                    self.metrics.update(
                        {
                            "frame_name": f"{self.pan_cached_sample['name']} (pan #{self.pan_step})",
                            "frame_idx": self.pan_step,
                            "total_frames": len(uavcb_list),
                            "detections": int(len(xyxy)),
                            "active_tracks": active_ids,
                            "top_conf": round(float(np.max(confs)), 3) if len(confs) else 0.0,
                            "infer_ms": round(infer_ms, 2),
                            "e2e_ms": round(e2e_ms, 2),
                            "capable_fps": round(1000.0 / max(e2e_ms, 0.1), 1),
                        }
                    )

                if video_fps > 0:
                    dt = time.perf_counter() - t_frame0
                    sleep_s = (1.0 / video_fps) - dt
                    if sleep_s > 0:
                        time.sleep(sleep_s)

            # ---------------------------------------------------------------
            # MODE 3: RGBT-TINY CONTINUOUS VIDEO SEQUENCE + BYTETRACK
            # ---------------------------------------------------------------
            elif mode == "rgbt_seq":
                if not self.rgbt_frames:
                    time.sleep(0.1)
                    continue

                if not playing and step_req == 0 and not force_refresh:
                    time.sleep(0.03)
                    continue

                t_frame0 = time.perf_counter()
                if step_req != 0:
                    rgbt_idx = (rgbt_idx + step_req) % len(self.rgbt_frames)
                elif playing:
                    rgbt_idx = (rgbt_idx + 1) % len(self.rgbt_frames)
                    if rgbt_idx == 0:
                        self._reset_tracker()
                with self.lock:
                    self.rgbt_idx = rgbt_idx

                item = self.rgbt_frames[rgbt_idx]
                rgb_bgr = cv2.imread(item["rgb_path"], cv2.IMREAD_COLOR)
                ir_gray = cv2.imread(item["ir_path"], cv2.IMREAD_GRAYSCALE) if item["ir_path"] else None
                if rgb_bgr is None:
                    time.sleep(0.05)
                    continue

                if ir_gray is None:
                    ir_gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
                ir_h, ir_w = ir_gray.shape[:2]
                gt_boxes = parse_yolo_drone_gt(item["label_path"], ir_w, ir_h, drone_cls=5)

                xyxy, confs, ids, infer_ms, e2e_ms = self._infer(rgb_bgr, ir_gray, persist=True)
                self._update_trails(xyxy, ids)

                canvas = render_side_by_side(
                    rgb_bgr,
                    ir_gray,
                    xyxy,
                    confs,
                    ids,
                    gt_boxes_ir=gt_boxes,
                    gt_boxes_rgb=gt_boxes,
                    trails=self.trails,
                    show_gt=show_gt,
                    show_zoom=show_zoom,
                    mode_tag="RGBT-Tiny Real Video + ByteTrack",
                    frame_label=f"{item['name']} ({rgbt_idx + 1}/{len(self.rgbt_frames)})",
                )
                self._publish_frame(canvas)

                active_ids = len([t for t in ids if t >= 0])
                with self.lock:
                    self.metrics.update(
                        {
                            "frame_name": item["name"],
                            "frame_idx": rgbt_idx + 1,
                            "total_frames": len(self.rgbt_frames),
                            "detections": int(len(xyxy)),
                            "active_tracks": active_ids,
                            "top_conf": round(float(np.max(confs)), 3) if len(confs) else 0.0,
                            "infer_ms": round(infer_ms, 2),
                            "e2e_ms": round(e2e_ms, 2),
                            "capable_fps": round(1000.0 / max(e2e_ms, 0.1), 1),
                        }
                    )

                if video_fps > 0:
                    dt = time.perf_counter() - t_frame0
                    sleep_s = (1.0 / video_fps) - dt
                    if sleep_s > 0:
                        time.sleep(sleep_s)
          except Exception:
            traceback.print_exc()
            time.sleep(0.2)

    def close(self):
        self._stop.set()
        self.telemetry.stop()
        if self.fusion_runner is not None:
            self.fusion_runner.close()


# ---------------------------------------------------------------------------
# 5. WEB DASHBOARD HTML (Single self-contained page)
# ---------------------------------------------------------------------------
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Pi 5 + Hailo-8 | RGB+IR Drone Detection &amp; Tracking Demo</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --border: #243044;
    --text: #e6edf3;
    --muted: #8b9bb4;
    --accent: #22c55e;
    --blue: #38bdf8;
    --amber: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    padding: 14px 18px;
  }
  .header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
  }
  .title {
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: 0.2px;
  }
  .subtitle { color: var(--muted); font-size: 0.85rem; margin-top: 2px; }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; }
  .tab {
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 8px 14px;
    border-radius: 8px;
    cursor: pointer;
    font-weight: 600;
    font-size: 0.88rem;
  }
  .tab.active {
    background: #143625;
    border-color: var(--accent);
    color: #86efac;
  }
  .tab:disabled { opacity: 0.4; cursor: not-allowed; }
  .metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 10px;
    margin-bottom: 12px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .card .label { font-size: 0.72rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.5px; }
  .card .val { font-size: 1.35rem; font-weight: 700; margin-top: 3px; }
  .card .val.green { color: var(--accent); }
  .card .val.blue { color: var(--blue); }
  .card .val.amber { color: var(--amber); }
  .stage {
    background: #05080d;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    justify-content: center;
    margin-bottom: 12px;
  }
  .stage img {
    width: 100%;
    max-width: 1320px;
    height: auto;
    display: block;
  }
  .controls {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
  }
  button.btn {
    background: #1e293b;
    color: var(--text);
    border: 1px solid #334155;
    padding: 7px 13px;
    border-radius: 7px;
    cursor: pointer;
    font-weight: 600;
    font-size: 0.86rem;
  }
  button.btn:hover { background: #2b3a52; }
  button.btn.primary { background: #166534; border-color: var(--accent); }
  select, input[type="range"] {
    background: #0f172a;
    color: var(--text);
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 0.86rem;
  }
  .ctrl-group {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 0.85rem;
    color: var(--muted);
  }
  .legend {
    margin-left: auto;
    display: flex;
    gap: 14px;
    font-size: 0.82rem;
    color: var(--muted);
  }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="title">Raspberry Pi 5 + Hailo-8 &mdash; RGB+IR Drone Detection &amp; Tracking</div>
      <div class="subtitle" id="sub-info">Loading model info...</div>
    </div>
    <div class="tabs">
      <button class="tab" id="tab-inspect" onclick="setMode('uavcb_inspect')">1. UAV-CB Fusion Inspector</button>
      <button class="tab" id="tab-pan" onclick="setMode('uavcb_pan')">2. UAV-CB Tracking (Pan)</button>
      <button class="tab" id="tab-rgbt" onclick="setMode('rgbt_seq')">3. RGBT-Tiny Video</button>
    </div>
  </div>

  <div class="metrics">
    <div class="card"><div class="label">Hailo-8 Inference</div><div class="val green" id="m-infer">-- ms</div></div>
    <div class="card"><div class="label">End-to-End Capable</div><div class="val green" id="m-fps">-- FPS</div></div>
    <div class="card"><div class="label">Detections / Tracks</div><div class="val blue" id="m-det">0 / 0</div></div>
    <div class="card"><div class="label">Top Confidence</div><div class="val" id="m-conf">--</div></div>
    <div class="card"><div class="label">Pi 5 CPU / RAM</div><div class="val amber" id="m-sys">--</div></div>
    <div class="card"><div class="label">SoC Temp</div><div class="val" id="m-temp">--</div></div>
  </div>

  <div class="stage">
    <img id="stream" src="/stream.mjpg" alt="Live RGB+IR Stream" />
  </div>

  <div class="controls">
    <button class="btn primary" id="btn-play" onclick="sendCtrl({toggle_play: true})">Pause</button>
    <button class="btn" onclick="sendCtrl({step: -1})">&larr; Prev</button>
    <button class="btn" onclick="sendCtrl({step: 1})">Next &rarr;</button>
    <button class="btn" id="btn-next-scene" style="display:none" onclick="sendCtrl({next_scene: true})">Next UAV-CB Scene</button>
    <button class="btn" id="btn-reset-seq" style="display:none" onclick="sendCtrl({reset_seq: true})">Restart Clip</button>

    <div class="ctrl-group" id="grp-cat">
      <span>Category:</span>
      <select id="sel-cat" onchange="sendCtrl({category: this.value})">
        <option value="all">All</option>
        <option value="building">building</option>
        <option value="cloud">cloud</option>
        <option value="ground">ground</option>
        <option value="powerline">powerline</option>
        <option value="vegetation">vegetation</option>
      </select>
    </div>

    <div class="ctrl-group" id="grp-inspect-fps">
      <span>Slide Speed:</span>
      <select id="sel-inspect-fps" onchange="sendCtrl({display_fps: parseFloat(this.value)})">
        <option value="0.5">0.5 FPS (2s)</option>
        <option value="1" selected>1 FPS (1s)</option>
        <option value="2">2 FPS</option>
        <option value="5">5 FPS</option>
        <option value="0">Max Speed</option>
      </select>
    </div>

    <div class="ctrl-group" id="grp-video-fps" style="display:none">
      <span>Video Speed:</span>
      <select id="sel-video-fps" onchange="sendCtrl({video_fps: parseFloat(this.value)})">
        <option value="10">10 FPS</option>
        <option value="18" selected>18 FPS</option>
        <option value="30">30 FPS</option>
        <option value="0">Max Speed</option>
      </select>
    </div>

    <div class="ctrl-group">
      <span>Conf: <strong id="lbl-conf">0.25</strong></span>
      <input type="range" id="rng-conf" min="0.05" max="0.80" step="0.05" value="0.25"
             oninput="document.getElementById('lbl-conf').textContent=parseFloat(this.value).toFixed(2)"
             onchange="sendCtrl({conf: parseFloat(this.value)})" />
    </div>

    <label class="ctrl-group"><input type="checkbox" id="chk-gt" checked onchange="sendCtrl({show_gt: this.checked})" /> GT Box</label>
    <label class="ctrl-group"><input type="checkbox" id="chk-zoom" checked onchange="sendCtrl({show_zoom: this.checked})" /> 4x Zoom</label>

    <div class="legend">
      <span><span class="dot" style="background:#00ff64"></span>Prediction / Track</span>
      <span><span class="dot" style="background:#28a0ff"></span>Ground Truth</span>
    </div>
  </div>

<script>
async function sendCtrl(payload) {
  try {
    const res = await fetch('/api/control', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const st = await res.json();
    renderStatus(st);
  } catch (e) {}
}

function setMode(m) { sendCtrl({mode: m}); }

function renderStatus(st) {
  document.getElementById('sub-info').textContent =
    `Model: ${st.model_name} (${st.channels}-Ch) | Frame: ${st.frame_name}`;
  document.getElementById('m-infer').textContent = `${st.infer_ms.toFixed(1)} ms`;
  document.getElementById('m-fps').textContent = `${st.capable_fps.toFixed(1)} FPS`;
  document.getElementById('m-det').textContent = `${st.detections} / ${st.active_tracks}`;
  document.getElementById('m-conf').textContent = st.top_conf > 0 ? st.top_conf.toFixed(2) : 'none';
  document.getElementById('m-sys').textContent = `${st.cpu_pct}% | ${st.ram_mb.toFixed(0)} MB`;
  document.getElementById('m-temp').textContent = st.temp_c > 0 ? `${st.temp_c.toFixed(1)} C` : 'N/A';

  document.getElementById('btn-play').textContent = st.playing ? 'Pause' : 'Play';
  document.getElementById('tab-inspect').classList.toggle('active', st.mode === 'uavcb_inspect');
  document.getElementById('tab-pan').classList.toggle('active', st.mode === 'uavcb_pan');
  document.getElementById('tab-rgbt').classList.toggle('active', st.mode === 'rgbt_seq');
  document.getElementById('tab-rgbt').disabled = !st.has_rgbt;

  document.getElementById('grp-cat').style.display = (st.mode === 'rgbt_seq') ? 'none' : 'flex';
  document.getElementById('grp-inspect-fps').style.display = (st.mode === 'uavcb_inspect') ? 'flex' : 'none';
  document.getElementById('grp-video-fps').style.display = (st.mode !== 'uavcb_inspect') ? 'flex' : 'none';
  document.getElementById('btn-next-scene').style.display = (st.mode === 'uavcb_pan') ? 'inline-block' : 'none';
  document.getElementById('btn-reset-seq').style.display = (st.mode === 'rgbt_seq') ? 'inline-block' : 'none';

  document.getElementById('chk-gt').checked = st.show_gt;
  document.getElementById('chk-zoom').checked = st.show_zoom;
}

async function poll() {
  try {
    const res = await fetch('/api/status');
    const st = await res.json();
    renderStatus(st);
  } catch (e) {}
  setTimeout(poll, 350);
}
poll();

// Keyboard shortcuts for presenting: Space = play/pause, Left/Right = step
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.code === 'Space') { e.preventDefault(); sendCtrl({toggle_play: true}); }
  else if (e.code === 'ArrowRight') { sendCtrl({step: 1}); }
  else if (e.code === 'ArrowLeft') { sendCtrl({step: -1}); }
});
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 6. HTTP SERVER
# ---------------------------------------------------------------------------
ENGINE: DemoEngine | None = None


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class DemoHTTPHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/status":
            body = json.dumps(ENGINE.get_status()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_sent = None
            try:
                while True:
                    with ENGINE.jpeg_lock:
                        data = ENGINE.last_jpeg
                    if data is not None and data is not last_sent:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
                        last_sent = data
                    time.sleep(0.025)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/control":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                payload = {}
            st = ENGINE.update_control(payload)
            body = json.dumps(st).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, format, *args):
        return


# ---------------------------------------------------------------------------
# 7. MAIN ENTRYPOINT
# ---------------------------------------------------------------------------
def main():
    global ENGINE
    repo_root = Path(__file__).resolve().parents[2]
    default_uavcb = Path("/home/group6/Documents/group_6_RGBIR_2026/uav-cb")
    if not default_uavcb.is_dir():
        default_uavcb = repo_root.parent / "UAV-CB"
    default_rgbt_seq = Path("/home/group6/Documents/group_6_RGBIR_2026/images/DJI_0155_2")

    parser = argparse.ArgumentParser(description="Raspberry Pi 5 Hailo-8 Interactive Demo Dashboard")
    parser.add_argument("--model-dir", type=str, default=None, help="Path to *_hailo_model folder or .pt/.onnx")
    parser.add_argument("--source", type=str, default=str(default_uavcb), help="UAV-CB dataset root folder")
    parser.add_argument("--pairs-csv", type=str, default=str(repo_root / "metadata" / "pairs.csv"))
    parser.add_argument("--assignment-csv", type=str, default=str(repo_root / "splits" / "official" / "assignment.csv"))
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--rgbt-seq", type=str, default=str(default_rgbt_seq), help="RGBT-Tiny sequence dir (containing 00/ and 01/)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    model_dir = args.model_dir or auto_locate_hailo_model_dir()

    uavcb_samples = load_uavcb_samples(
        Path(args.source),
        Path(args.pairs_csv),
        Path(args.assignment_csv) if args.assignment_csv else None,
        split=args.split,
    )
    rgbt_frames = load_rgbt_sequence(Path(args.rgbt_seq) if args.rgbt_seq else None)

    print(f"[DEMO] UAV-CB samples loaded ({args.split}): {len(uavcb_samples)}")
    print(f"[DEMO] RGBT-Tiny sequence frames loaded ({args.rgbt_seq}): {len(rgbt_frames)}")
    if not uavcb_samples and not rgbt_frames:
        raise RuntimeError("No UAV-CB samples or RGBT-Tiny frames found. Check --source and --rgbt-seq paths.")

    ENGINE = DemoEngine(
        model_dir=model_dir,
        uavcb_samples=uavcb_samples,
        rgbt_frames=rgbt_frames,
        imgsz=args.imgsz,
        conf=args.conf,
    )

    server = ThreadingHTTPServer(("0.0.0.0", args.port), DemoHTTPHandler)
    print(f"[DEMO] Dashboard running at: http://localhost:{args.port}/  (or http://<PI_IP>:{args.port}/)")
    print("[DEMO] Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[DEMO] Shutting down...")
    finally:
        server.server_close()
        ENGINE.close()


if __name__ == "__main__":
    main()
