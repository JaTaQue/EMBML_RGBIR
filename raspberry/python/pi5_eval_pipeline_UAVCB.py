import argparse
import csv
import gc
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from types import SimpleNamespace

import cv2
import numpy as np
import psutil
import yaml
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except ImportError:
    ORT_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from hailo_platform import (
        HEF,
        ConfigureParams,
        FormatType,
        HailoStreamInterface,
        InferVStreams,
        InputVStreamParams,
        OutputVStreamParams,
        VDevice,
    )
    HAILO_AVAILABLE = True
except ImportError:
    HAILO_AVAILABLE = False


# ---------------------------------------------------------------------------
# 1. SYSTEM TELEMETRY MONITOR (Pi 5 CPU, RAM, SoC Temp)
# ---------------------------------------------------------------------------
def get_pi_temp() -> float:
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"], text=True)
        return float(out.replace("temp=", "").replace("'C\n", ""))
    except Exception:
        return -1.0


class ResourceProfiler:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.proc = psutil.Process()
        self.cpu_samples = []
        self.ram_samples = []
        self.temp_samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            self.cpu_samples.append(psutil.cpu_percent(interval=self.interval))
            self.ram_samples.append(self.proc.memory_info().rss / (1024 * 1024))
            t = get_pi_temp()
            if t > 0:
                self.temp_samples.append(t)

    def start(self):
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join()
        return {
            "avg_cpu_pct": round(float(np.mean(self.cpu_samples)), 2) if self.cpu_samples else 0.0,
            "peak_cpu_pct": round(float(np.max(self.cpu_samples)), 2) if self.cpu_samples else 0.0,
            "avg_ram_mb": round(float(np.mean(self.ram_samples)), 2) if self.ram_samples else 0.0,
            "peak_ram_mb": round(float(np.max(self.ram_samples)), 2) if self.ram_samples else 0.0,
            "peak_soc_temp_c": round(float(np.max(self.temp_samples)), 1) if self.temp_samples else -1.0,
        }


# ---------------------------------------------------------------------------
# 2. CAMERA SIMULATOR (UAV-CB Paired RGB+IR Split Loader, Seq, Video, Dummy)
# ---------------------------------------------------------------------------
class CameraSimulator:
    """Streams paired RGB + Thermal frames from UAV-CB split CSVs, folder/video, or dummy generator."""

    def __init__(
        self,
        source: str | None,
        pairs_csv: str | None = None,
        assignment_csv: str | None = None,
        split: str = "test",
        dummy_frames: int = 300,
        width: int = 640,
        height: int = 512,
    ):
        self.mode = "dummy"
        self.image_paths = []
        self.uavcb_samples = []  # list of dicts: {name, rgb_path, ir_path, gt_xyxy}
        self.cap = None
        self.dummy_frames = dummy_frames
        self.width = width
        self.height = height
        self.idx = 0

        if source:
            p = Path(source)
            # Case 1: UAV-CB dataset root containing category subfolders (building, cloud, etc.)
            if p.is_dir() and (p / "building").is_dir() and pairs_csv and Path(pairs_csv).is_file():
                allowed_clips = None
                if assignment_csv and Path(assignment_csv).is_file():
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
                        rgb_path = p / cat / "visible" / rgb_name
                        ir_path = p / cat / "thermal" / ir_name

                        # Ground-truth boxes in 640x512 space (thermal box for fusion/ir, rgb box for rgb_own)
                        xc = float(row["ir_xc"])
                        yc = float(row["ir_yc"])
                        bw = float(row["ir_w"])
                        bh = float(row["ir_h"])
                        gt_ir_xyxy = [xc - bw / 2.0, yc - bh / 2.0, xc + bw / 2.0, yc + bh / 2.0]

                        gt_rgb_xyxy = gt_ir_xyxy
                        rgb_in_frame = int(float(row.get("rgb_in_frame", 1)))
                        try:
                            rxc = float(row["rgb_xc"])
                            ryc = float(row["rgb_yc"])
                            rbw = float(row["rgb_w"])
                            rbh = float(row["rgb_h"])
                            if rbw > 0 and rbh > 0:
                                gt_rgb_xyxy = [rxc - rbw / 2.0, ryc - rbh / 2.0, rxc + rbw / 2.0, ryc + rbh / 2.0]
                        except (KeyError, ValueError):
                            pass

                        if rgb_path.is_file() and ir_path.is_file():
                            self.uavcb_samples.append(
                                {
                                    "name": stem,
                                    "category": cat,
                                    "rgb_path": str(rgb_path),
                                    "ir_path": str(ir_path),
                                    "gt_xyxy": gt_ir_xyxy,
                                    "gt_ir_xyxy": gt_ir_xyxy,
                                    "gt_rgb_xyxy": gt_rgb_xyxy,
                                    "rgb_in_frame": rgb_in_frame,
                                }
                            )
                if self.uavcb_samples:
                    self.mode = f"uavcb_{split}"

            # Case 2: Single image sequence directory
            elif p.is_dir():
                exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
                self.image_paths = sorted([f for f in p.iterdir() if f.suffix.lower() in exts])
                if self.image_paths:
                    self.mode = "image_seq"

            # Case 3: Video file
            elif p.is_file():
                self.cap = cv2.VideoCapture(str(p))
                if self.cap.isOpened():
                    self.mode = "video"

    def __len__(self) -> int:
        if self.mode.startswith("uavcb_"):
            return len(self.uavcb_samples)
        if self.mode == "image_seq":
            return len(self.image_paths)
        if self.mode == "video":
            return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or self.dummy_frames
        return self.dummy_frames

    def read(self):
        """Returns (ok, rgb_bgr, ir_gray, sample_meta)."""
        if self.mode.startswith("uavcb_"):
            if self.idx >= len(self.uavcb_samples):
                return False, None, None, None
            sample = self.uavcb_samples[self.idx]
            self.idx += 1
            rgb_bgr = cv2.imread(sample["rgb_path"], cv2.IMREAD_COLOR)
            ir_gray = cv2.imread(sample["ir_path"], cv2.IMREAD_GRAYSCALE)
            if rgb_bgr is None or ir_gray is None:
                return False, None, None, None
            return True, rgb_bgr, ir_gray, sample

        if self.mode == "image_seq":
            if self.idx >= len(self.image_paths):
                return False, None, None, None
            frame = cv2.imread(str(self.image_paths[self.idx]))
            self.idx += 1
            return frame is not None, frame, None, None

        if self.mode == "video":
            ret, frame = self.cap.read()
            self.idx += 1
            return ret, frame, None, None

        if self.idx >= self.dummy_frames:
            return False, None, None, None
        self.idx += 1
        rgb_bgr = np.random.randint(0, 255, (self.height, self.width, 3), dtype=np.uint8)
        ir_gray = np.random.randint(0, 255, (self.height, self.width), dtype=np.uint8)
        return True, rgb_bgr, ir_gray, None

    def release(self):
        if self.cap is not None:
            self.cap.release()


# ---------------------------------------------------------------------------
# 3. NATIVE HAILO-8 4-CHANNEL FUSION DETECTOR (for [640, 640, 4] HEF)
# ---------------------------------------------------------------------------
class TrackerDetections:
    """Minimal subscriptable detection container compatible with Ultralytics BYTETracker.update()."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, xywh: np.ndarray | None = None):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        if xywh is None:
            if len(self.xyxy) > 0:
                self.xywh = np.column_stack(
                    [
                        (self.xyxy[:, 0] + self.xyxy[:, 2]) / 2.0,
                        (self.xyxy[:, 1] + self.xyxy[:, 3]) / 2.0,
                        self.xyxy[:, 2] - self.xyxy[:, 0],
                        self.xyxy[:, 3] - self.xyxy[:, 1],
                    ]
                ).astype(np.float32)
            else:
                self.xywh = np.empty((0, 4), dtype=np.float32)
        else:
            self.xywh = np.asarray(xywh, dtype=np.float32).reshape(-1, 4)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx):
        return TrackerDetections(
            self.xyxy[idx],
            self.conf[idx],
            self.cls[idx],
            self.xywh[idx],
        )


def infer_modality_from_path(model_path: Path, channels: int) -> str:
    if channels == 4:
        return "fusion"
    low = str(model_path).lower()
    if "fusion" in low:
        return "fusion"
    if "rgb" in low:
        return "rgb"
    if "_ir" in low or "/ir_" in low or low.startswith("ir_"):
        return "ir"
    return "rgb"


def prepare_input_hwc(rgb_bgr: np.ndarray, ir_gray: np.ndarray | None, imgsz: int, modality: str) -> np.ndarray:
    """Returns contiguous uint8 HWC input tensor for Hailo / ONNX / PyTorch."""
    if ir_gray is None:
        ir_gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
    if modality == "fusion":
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        rgb_resized = cv2.resize(rgb, (imgsz, imgsz))
        ir_resized = cv2.resize(ir_gray, (imgsz, imgsz))[..., None]
        return np.ascontiguousarray(np.concatenate([rgb_resized, ir_resized], axis=-1), dtype=np.uint8)
    if modality == "ir":
        ir_resized = cv2.resize(ir_gray, (imgsz, imgsz))
        return np.ascontiguousarray(np.repeat(ir_resized[..., None], 3, axis=-1), dtype=np.uint8)
    # modality == "rgb"
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(cv2.resize(rgb, (imgsz, imgsz)), dtype=np.uint8)


def decode_yolo_1x5xN(
    pred: np.ndarray,
    orig_w: int,
    orig_h: int,
    imgsz: int,
    conf: float,
    iou_thr: float = 0.45,
):
    """Decodes single-class YOLO output of shape (1, 5, N) or (5, N) -> (xyxy, scores) in orig_w x orig_h."""
    arr = np.asarray(pred, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] == 5 and arr.shape[1] != 5:
        arr = arr.T  # (N, 5): cx, cy, w, h, score

    scores = arr[:, 4]
    keep = scores >= conf
    if not np.any(keep):
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    sel = arr[keep]
    sx = orig_w / float(imgsz)
    sy = orig_h / float(imgsz)

    cx = sel[:, 0] * sx
    cy = sel[:, 1] * sy
    bw = sel[:, 2] * sx
    bh = sel[:, 3] * sy
    x1 = np.clip(cx - bw / 2.0, 0, orig_w)
    y1 = np.clip(cy - bh / 2.0, 0, orig_h)
    x2 = np.clip(cx + bw / 2.0, 0, orig_w)
    y2 = np.clip(cy + bh / 2.0, 0, orig_h)

    boxes_xywh = [[float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])] for i in range(len(sel))]
    sel_scores = [float(sel[i, 4]) for i in range(len(sel))]

    indices = cv2.dnn.NMSBoxes(boxes_xywh, sel_scores, conf, iou_thr)
    if len(indices) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    idx_flat = np.array(indices).flatten()
    xyxy = np.array(
        [[x1[i], y1[i], x2[i], y2[i]] for i in idx_flat],
        dtype=np.float32,
    )
    out_scores = np.array([sel_scores[i] for i in idx_flat], dtype=np.float32)
    return xyxy, out_scores


class Hailo4ChFusionRunner:
    """Native Hailo-8 HEF runner supporting 4-Ch Fusion, 3-Ch IR, and 3-Ch RGB models."""

    def __init__(
        self,
        hef_path: Path,
        imgsz: int = 640,
        conf: float = 0.20,
        iou_thr: float = 0.45,
        modality: str = "fusion",
    ):
        if not HAILO_AVAILABLE:
            raise RuntimeError("hailo_platform is not installed in this Python environment.")
        self.imgsz = imgsz
        self.conf = conf
        self.iou_thr = iou_thr
        self.modality = modality

        tracker_args = SimpleNamespace(
            track_high_thresh=max(conf, 0.25),
            track_low_thresh=0.1,
            new_track_thresh=max(conf, 0.25),
            track_buffer=30,
            match_thresh=0.8,
            fuse_score=True,
            frame_rate=15,
        )
        self.tracker = BYTETracker(tracker_args)

        self.hef = HEF(str(hef_path))
        self.target = VDevice()
        cfg_params = ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe)
        self.network_groups = self.target.configure(self.hef, cfg_params)
        self.network_group = self.network_groups[0]
        self.ng_params = self.network_group.create_params()

        self.in_info = self.hef.get_input_vstream_infos()[0]
        self.in_name = self.in_info.name
        self.out_infos = self.hef.get_output_vstream_infos()

        self.in_params = InputVStreamParams.make_from_network_group(
            self.network_group, quantized=True, format_type=FormatType.UINT8
        )
        # Request FLOAT32 so HailoRT automatically dequantizes uint8/uint16 logits & DFL bins
        self.out_params = OutputVStreamParams.make_from_network_group(
            self.network_group, quantized=False, format_type=FormatType.FLOAT32
        )

        self.ng_ctx = self.network_group.activate(self.ng_params)
        self.ng_ctx.__enter__()
        self.infer_ctx = InferVStreams(self.network_group, self.in_params, self.out_params)
        self.infer_pipeline = self.infer_ctx.__enter__()

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))

    @staticmethod
    def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        e = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e / np.sum(e, axis=axis, keepdims=True)

    def _decode_raw_heads(self, raw_dict: dict, orig_w: int, orig_h: int):
        # Group outputs by spatial grid size (80, 40, 20)
        by_grid = {}
        for name, arr in raw_dict.items():
            a = np.asarray(arr[0], dtype=np.float32)  # (H, W, C)
            gh, gw, gc = a.shape
            by_grid.setdefault((gh, gw), {})[gc] = a

        all_boxes = []
        all_scores = []

        for (gh, gw), ch_map in sorted(by_grid.items(), key=lambda x: -x[0][0]):
            stride_x = orig_w / float(gw)
            stride_y = orig_h / float(gh)

            cls_map = ch_map.get(1)
            box_map = ch_map.get(64) if 64 in ch_map else ch_map.get(4)
            if cls_map is None or box_map is None:
                continue

            probs = self._sigmoid(cls_map[..., 0])  # (gh, gw)
            ys, xs = np.where(probs >= self.conf)
            if len(xs) == 0:
                continue

            sel_scores = probs[ys, xs]
            sel_box = box_map[ys, xs]  # (N, 64) or (N, 4)

            if sel_box.shape[-1] == 64:
                # DFL distribution over 16 bins per side (l, t, r, b)
                dfl = self._softmax(sel_box.reshape(-1, 4, 16), axis=-1)
                bins = np.arange(16, dtype=np.float32)
                ltrb = np.sum(dfl * bins, axis=-1)  # (N, 4)
            else:
                ltrb = sel_box  # direct (l, t, r, b)

            cx = xs.astype(np.float32) + 0.5
            cy = ys.astype(np.float32) + 0.5
            x1 = np.clip((cx - ltrb[:, 0]) * stride_x, 0, orig_w)
            y1 = np.clip((cy - ltrb[:, 1]) * stride_y, 0, orig_h)
            x2 = np.clip((cx + ltrb[:, 2]) * stride_x, 0, orig_w)
            y2 = np.clip((cy + ltrb[:, 3]) * stride_y, 0, orig_h)

            for i in range(len(sel_scores)):
                w_box = float(x2[i] - x1[i])
                h_box = float(y2[i] - y1[i])
                if w_box > 1.0 and h_box > 1.0:
                    all_boxes.append([float(x1[i]), float(y1[i]), w_box, h_box])
                    all_scores.append(float(sel_scores[i]))

        if not all_boxes:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        indices = cv2.dnn.NMSBoxes(all_boxes, all_scores, self.conf, self.iou_thr)
        if len(indices) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        idx_flat = np.array(indices).flatten()
        xyxy = np.array(
            [
                [
                    all_boxes[i][0],
                    all_boxes[i][1],
                    all_boxes[i][0] + all_boxes[i][2],
                    all_boxes[i][1] + all_boxes[i][3],
                ]
                for i in idx_flat
            ],
            dtype=np.float32,
        )
        scores = np.array([all_scores[i] for i in idx_flat], dtype=np.float32)
        return xyxy, scores

    def infer_and_track(self, rgb_bgr: np.ndarray, ir_gray: np.ndarray | None, persist: bool = True):
        if ir_gray is None:
            ir_gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
        # Decode boxes in thermal image space (640x512) to match pairs.csv ir_xc/ir_yc ground truth
        orig_h, orig_w = ir_gray.shape[:2]

        t_pre0 = time.perf_counter()
        tensor_hwc = prepare_input_hwc(rgb_bgr, ir_gray, self.imgsz, self.modality)
        batch_input = np.expand_dims(tensor_hwc, axis=0)
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        t_inf0 = time.perf_counter()
        raw_out = self.infer_pipeline.infer({self.in_name: batch_input})
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0

        t_post0 = time.perf_counter()
        boxes_xyxy, scores = self._decode_raw_heads(raw_out, orig_w, orig_h)
        clss = np.zeros(len(boxes_xyxy), dtype=np.float32)

        track_ids = np.full(len(boxes_xyxy), -1, dtype=int)
        if persist:
            dets_obj = TrackerDetections(xyxy=boxes_xyxy, conf=scores, cls=clss)
            tracks = self.tracker.update(dets_obj, rgb_bgr)
            if len(tracks) > 0:
                boxes_xyxy = tracks[:, :4].astype(np.float32)
                track_ids = tracks[:, 4].astype(int)
                scores = tracks[:, 5].astype(np.float32)
            elif len(boxes_xyxy) > 0:
                # Tracker may still be warming up (unconfirmed) on frame 1; keep raw detections visible
                track_ids = np.full(len(boxes_xyxy), -1, dtype=int)

        post_ms = (time.perf_counter() - t_post0) * 1000.0
        return boxes_xyxy, scores, track_ids, {"preprocess": pre_ms, "inference": infer_ms, "postprocess": post_ms}

    def close(self):
        try:
            self.infer_ctx.__exit__(None, None, None)
            self.ng_ctx.__exit__(None, None, None)
            self.target.release()
        except Exception:
            pass


HailoNativeRunner = Hailo4ChFusionRunner


class OnnxCpuRunner:
    """ONNX Runtime CPU runner supporting 4-Ch Fusion, 3-Ch IR, and 3-Ch RGB YOLO models."""

    def __init__(
        self,
        onnx_path: Path,
        imgsz: int = 640,
        conf: float = 0.20,
        iou_thr: float = 0.45,
        modality: str = "fusion",
    ):
        if not ORT_AVAILABLE:
            raise RuntimeError("onnxruntime is not installed. Install with: pip install onnxruntime")
        self.imgsz = imgsz
        self.conf = conf
        self.iou_thr = iou_thr
        self.modality = modality

        tracker_args = SimpleNamespace(
            track_high_thresh=max(conf, 0.25),
            track_low_thresh=0.1,
            new_track_thresh=max(conf, 0.25),
            track_buffer=30,
            match_thresh=0.8,
            fuse_score=True,
            frame_rate=15,
        )
        self.tracker = BYTETracker(tracker_args)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, os.cpu_count() or 4)
        self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.in_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name

    def infer_and_track(self, rgb_bgr: np.ndarray, ir_gray: np.ndarray | None, persist: bool = True):
        if ir_gray is None:
            ir_gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
        orig_h, orig_w = ir_gray.shape[:2]

        t_pre0 = time.perf_counter()
        hwc = prepare_input_hwc(rgb_bgr, ir_gray, self.imgsz, self.modality)
        chw = np.ascontiguousarray(hwc.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        batch_input = np.expand_dims(chw, axis=0)
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        t_inf0 = time.perf_counter()
        raw_out = self.session.run([self.out_name], {self.in_name: batch_input})[0]
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0

        t_post0 = time.perf_counter()
        boxes_xyxy, scores = decode_yolo_1x5xN(raw_out, orig_w, orig_h, self.imgsz, self.conf, self.iou_thr)
        clss = np.zeros(len(boxes_xyxy), dtype=np.float32)
        track_ids = np.full(len(boxes_xyxy), -1, dtype=int)
        if persist:
            dets_obj = TrackerDetections(xyxy=boxes_xyxy, conf=scores, cls=clss)
            tracks = self.tracker.update(dets_obj, rgb_bgr)
            if len(tracks) > 0:
                boxes_xyxy = tracks[:, :4].astype(np.float32)
                track_ids = tracks[:, 4].astype(int)
                scores = tracks[:, 5].astype(np.float32)
        post_ms = (time.perf_counter() - t_post0) * 1000.0
        return boxes_xyxy, scores, track_ids, {"preprocess": pre_ms, "inference": infer_ms, "postprocess": post_ms}

    def close(self):
        self.session = None


class PyTorchCpuRunner:
    """PyTorch CPU runner supporting 4-Ch Fusion, 3-Ch IR, and 3-Ch RGB YOLO .pt models."""

    def __init__(
        self,
        pt_path: Path,
        imgsz: int = 640,
        conf: float = 0.20,
        iou_thr: float = 0.45,
        modality: str = "fusion",
    ):
        if not TORCH_AVAILABLE:
            raise RuntimeError("torch is not installed in this Python environment.")
        self.imgsz = imgsz
        self.conf = conf
        self.iou_thr = iou_thr
        self.modality = modality

        tracker_args = SimpleNamespace(
            track_high_thresh=max(conf, 0.25),
            track_low_thresh=0.1,
            new_track_thresh=max(conf, 0.25),
            track_buffer=30,
            match_thresh=0.8,
            fuse_score=True,
            frame_rate=15,
        )
        self.tracker = BYTETracker(tracker_args)

        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        self.model = ckpt["model"].float().eval()

    def infer_and_track(self, rgb_bgr: np.ndarray, ir_gray: np.ndarray | None, persist: bool = True):
        if ir_gray is None:
            ir_gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
        orig_h, orig_w = ir_gray.shape[:2]

        t_pre0 = time.perf_counter()
        hwc = prepare_input_hwc(rgb_bgr, ir_gray, self.imgsz, self.modality)
        chw = np.ascontiguousarray(hwc.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        tensor = torch.from_numpy(chw).unsqueeze(0)
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        t_inf0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(tensor)
        pred = out[0] if isinstance(out, (tuple, list)) else out
        raw_out = pred.cpu().numpy()
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0

        t_post0 = time.perf_counter()
        boxes_xyxy, scores = decode_yolo_1x5xN(raw_out, orig_w, orig_h, self.imgsz, self.conf, self.iou_thr)
        clss = np.zeros(len(boxes_xyxy), dtype=np.float32)
        track_ids = np.full(len(boxes_xyxy), -1, dtype=int)
        if persist:
            dets_obj = TrackerDetections(xyxy=boxes_xyxy, conf=scores, cls=clss)
            tracks = self.tracker.update(dets_obj, rgb_bgr)
            if len(tracks) > 0:
                boxes_xyxy = tracks[:, :4].astype(np.float32)
                track_ids = tracks[:, 4].astype(int)
                scores = tracks[:, 5].astype(np.float32)
        post_ms = (time.perf_counter() - t_post0) * 1000.0
        return boxes_xyxy, scores, track_ids, {"preprocess": pre_ms, "inference": infer_ms, "postprocess": post_ms}

    def close(self):
        self.model = None


# ---------------------------------------------------------------------------
# 4. TEST-SET DETECTION METRICS (IoU, Precision, Recall, AP50, AP50:95)
# ---------------------------------------------------------------------------
def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_uavcb_detection_metrics(
    predictions: list,
    ground_truths: list,
    op_conf: float = 0.25,
) -> tuple[dict, dict]:
    """Computes single-class Precision, Recall, F1, AP@50, AP@50:95, and full PR/F1 curve arrays."""
    if not ground_truths:
        return {}, {}
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    aps = []

    preds_sorted = sorted(predictions, key=lambda x: x["score"], reverse=True)
    num_gt = len(ground_truths)

    # Index ground truths by frame_idx for O(1) lookup (fast even at conf=0.001)
    gts_by_frame: dict[int, list[tuple[int, np.ndarray]]] = {}
    for g_idx, gt in enumerate(ground_truths):
        gts_by_frame.setdefault(gt["frame_idx"], []).append((g_idx, gt["box"]))

    pr_recalls = np.array([], dtype=np.float32)
    pr_precisions = np.array([], dtype=np.float32)
    pr_scores = np.array([], dtype=np.float32)
    pr_f1s = np.array([], dtype=np.float32)
    tp50_flags = np.array([], dtype=np.float32)

    for t_idx, iou_thr in enumerate(iou_thresholds):
        matched_gt = set()
        tp = np.zeros(len(preds_sorted), dtype=np.float32)
        fp = np.zeros(len(preds_sorted), dtype=np.float32)

        for i, pred in enumerate(preds_sorted):
            best_iou = 0.0
            best_gt_idx = -1
            for g_idx, g_box in gts_by_frame.get(pred["frame_idx"], ()):
                if g_idx in matched_gt:
                    continue
                iou = box_iou(pred["box"], g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx
            if best_iou >= iou_thr and best_gt_idx >= 0:
                tp[i] = 1.0
                matched_gt.add(best_gt_idx)
            else:
                fp[i] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / max(num_gt, 1)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

        # 101-point COCO-style AP interpolation
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([1.0], precisions, [0.0]))
        for j in range(len(mpre) - 1, 0, -1):
            mpre[j - 1] = max(mpre[j - 1], mpre[j])
        ap = float(np.mean([mpre[np.searchsorted(mrec, r)] for r in np.linspace(0.0, 1.0, 101)]))
        aps.append(ap)

        if t_idx == 0:
            tp50_flags = tp
            pr_recalls = recalls
            pr_precisions = precisions
            pr_scores = np.array([p["score"] for p in preds_sorted], dtype=np.float32)
            pr_f1s = (2.0 * pr_precisions * pr_recalls) / np.maximum(pr_precisions + pr_recalls, 1e-9)

    # Operating-point metrics (at op_conf)
    if len(pr_scores) > 0:
        op_mask = pr_scores >= op_conf
        tp50_total = int(np.sum(tp50_flags[op_mask]))
        fp50_total = int(np.sum(op_mask) - tp50_total)
        fn50_total = num_gt - tp50_total
        p50 = tp50_total / max(tp50_total + fp50_total, 1)
        r50 = tp50_total / max(num_gt, 1)
        f1_50 = 2 * p50 * r50 / max(p50 + r50, 1e-9)

        best_idx = int(np.argmax(pr_f1s))
        best_f1 = float(pr_f1s[best_idx])
        best_f1_conf = float(pr_scores[best_idx])
        best_f1_p = float(pr_precisions[best_idx])
        best_f1_r = float(pr_recalls[best_idx])
    else:
        tp50_total = fp50_total = 0
        fn50_total = num_gt
        p50 = r50 = f1_50 = 0.0
        best_f1 = best_f1_conf = best_f1_p = best_f1_r = 0.0

    # Downsample curve slightly if huge so JSON stays compact (~400 pts max)
    step = max(1, len(pr_recalls) // 400)
    idx_sub = np.arange(0, len(pr_recalls), step)
    if len(pr_recalls) > 0 and idx_sub[-1] != len(pr_recalls) - 1:
        idx_sub = np.append(idx_sub, len(pr_recalls) - 1)

    metrics = {
        "test_gt_boxes": num_gt,
        "op_conf_threshold": round(float(op_conf), 3),
        "test_TP_at_50": tp50_total,
        "test_FP_at_50": fp50_total,
        "test_FN_at_50": fn50_total,
        "drone_precision": round(float(p50), 4),
        "drone_recall": round(float(r50), 4),
        "drone_f1_score": round(float(f1_50), 4),
        "drone_best_f1": round(best_f1, 4),
        "drone_best_f1_conf": round(best_f1_conf, 3),
        "drone_mAP50": round(float(aps[0]), 4),
        "drone_mAP50_95": round(float(np.mean(aps)), 4),
    }
    curve_data = {
        "recalls": [round(float(x), 5) for x in pr_recalls[idx_sub]] if len(pr_recalls) else [],
        "precisions": [round(float(x), 5) for x in pr_precisions[idx_sub]] if len(pr_precisions) else [],
        "scores": [round(float(x), 5) for x in pr_scores[idx_sub]] if len(pr_scores) else [],
        "f1s": [round(float(x), 5) for x in pr_f1s[idx_sub]] if len(pr_f1s) else [],
        "mAP50": metrics["drone_mAP50"],
        "mAP50_95": metrics["drone_mAP50_95"],
        "best_f1": metrics["drone_best_f1"],
        "best_f1_conf": metrics["drone_best_f1_conf"],
        "best_f1_p": round(best_f1_p, 4),
        "best_f1_r": round(best_f1_r, 4),
        "op_conf": metrics["op_conf_threshold"],
        "op_p": metrics["drone_precision"],
        "op_r": metrics["drone_recall"],
        "op_f1": metrics["drone_f1_score"],
    }
    return metrics, curve_data


def save_pr_f1_plot(curve_data: dict, summary: dict, out_path: Path):
    """Generates a single presentation-ready PR Curve + Iso-F1 + mAP50/mAP50:95/F1 plot."""
    if not curve_data or not curve_data.get("recalls"):
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed; skipping PR curve plot.")
        return

    rec = np.array(curve_data["recalls"], dtype=np.float32)
    prec = np.array(curve_data["precisions"], dtype=np.float32)
    # Prepend (0, prec[0]) for clean curve start
    rec_plot = np.concatenate(([0.0], rec))
    prec_plot = np.concatenate(([prec[0]], prec))

    fig, ax = plt.subplots(figsize=(8.2, 6.2), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fbfcfe")

    # Iso-F1 dashed contour lines
    r_grid = np.linspace(0.01, 1.0, 200)
    for f_val in (0.2, 0.4, 0.6, 0.8, 0.9):
        p_iso = (f_val * r_grid) / np.maximum(2.0 * r_grid - f_val, 1e-6)
        valid = (p_iso >= 0.0) & (p_iso <= 1.0) & (2.0 * r_grid > f_val)
        if np.any(valid):
            ax.plot(r_grid[valid], p_iso[valid], linestyle="--", color="#cbd5e1", linewidth=0.9, zorder=1)
            ax.text(
                0.985,
                p_iso[valid][-1] + 0.012,
                f"F1={f_val:.1f}",
                fontsize=7.5,
                color="#94a3b8",
                ha="right",
                va="bottom",
            )

    # Main PR curve + shaded AP50 area
    ax.fill_between(rec_plot, prec_plot, alpha=0.14, color="#16a34a", zorder=2)
    ax.plot(
        rec_plot,
        prec_plot,
        color="#15803d",
        linewidth=2.6,
        zorder=3,
        label=f"PR Curve (mAP@50 = {curve_data['mAP50']:.3f} | mAP@50:95 = {curve_data['mAP50_95']:.3f})",
    )

    # Peak F1 star marker
    ax.scatter(
        [curve_data["best_f1_r"]],
        [curve_data["best_f1_p"]],
        marker="*",
        s=190,
        color="#dc2626",
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
        label=f"Peak F1 = {curve_data['best_f1']:.3f} (conf={curve_data['best_f1_conf']:.2f})",
    )

    # Operating-point marker (e.g. conf=0.25)
    ax.scatter(
        [curve_data["op_r"]],
        [curve_data["op_p"]],
        marker="o",
        s=75,
        color="#2563eb",
        edgecolors="white",
        linewidths=1.0,
        zorder=4,
        label=f"Op @ conf={curve_data['op_conf']:.2f}: F1={curve_data['op_f1']:.3f} (P={curve_data['op_p']:.2f}, R={curve_data['op_r']:.2f})",
    )

    # Clean summary metrics callout box
    backend = summary.get("backend", "")
    modality = summary.get("modality", "")
    fps = summary.get("e2e_fps", 0.0)
    inf_ms = summary.get("stage_infer_ms", 0.0)
    info_text = (
        f"mAP@50      : {curve_data['mAP50']:.4f}\n"
        f"mAP@50:95   : {curve_data['mAP50_95']:.4f}\n"
        f"Peak F1     : {curve_data['best_f1']:.4f} (@ {curve_data['best_f1_conf']:.2f})\n"
        f"F1 @ {curve_data['op_conf']:.2f}   : {curve_data['op_f1']:.4f}\n"
        f"Precision   : {curve_data['op_p']:.4f}\n"
        f"Recall      : {curve_data['op_r']:.4f}\n"
        f"Pi 5 Speed  : {fps:.1f} FPS ({inf_ms:.1f} ms infer)"
    )
    ax.text(
        0.03,
        0.04,
        info_text,
        transform=ax.transAxes,
        fontsize=9.0,
        family="monospace",
        verticalalignment="bottom",
        horizontalalignment="left",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="white", edgecolor="#94a3b8", alpha=0.94),
        zorder=6,
    )

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("Recall", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Precision", fontsize=11.5, fontweight="bold")
    ax.set_title(
        f"UAV-CB Test Split — Precision–Recall & F1 ({modality.upper()} | {backend})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, linestyle=":", alpha=0.55, color="#cbd5e1")
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.34), fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[INFO] Saved PR/F1 plot to: {out_path}")


# ---------------------------------------------------------------------------
# 5. OPTIONAL ZERO-FLASK MJPEG STREAM SERVER (http://<PI_IP>:5000)
# ---------------------------------------------------------------------------
class LiveFrameBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg_bytes = None

    def update(self, bgr_frame: np.ndarray):
        ok, buf = cv2.imencode(".jpg", bgr_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.lock:
                self.jpeg_bytes = buf.tobytes()


FRAME_BUFFER = LiveFrameBuffer()


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class MJPEGHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with FRAME_BUFFER.lock:
                    data = FRAME_BUFFER.jpeg_bytes
                if data is not None:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        return


# ---------------------------------------------------------------------------
# 6. MAIN EVALUATION & TRACKING PIPELINE
# ---------------------------------------------------------------------------
def auto_locate_hailo_model_dir() -> str:
    search_root = Path(__file__).resolve().parents[2]  # EMBML_RGBIR
    for hef in search_root.rglob("*.hef"):
        if (hef.parent / "metadata.yaml").is_file():
            return str(hef.parent)
    raise FileNotFoundError(f"Could not find a folder with both *.hef and metadata.yaml under {search_root}")


def main():
    repo_root = Path(__file__).resolve().parents[2]
    default_uavcb_root = repo_root.parent / "uav-cb"
    default_pairs_csv = repo_root / "metadata" / "pairs.csv"
    default_assign_csv = repo_root / "splits" / "official" / "assignment.csv"

    parser = argparse.ArgumentParser(description="Raspberry Pi 5 Hailo-8 / ONNX / PyTorch RGB-IR Fusion & Single-Modality Evaluator")
    parser.add_argument("--model-dir", type=str, default=None, help="Path to *_hailo_model folder or .hef/.pt/.onnx model")
    parser.add_argument("--modality", type=str, default="auto", choices=["auto", "fusion", "ir", "rgb"], help="Input modality (auto-detected from model path/channels)")
    parser.add_argument("--source", type=str, default=str(default_uavcb_root), help="UAV-CB root, sequence folder, or .mp4")
    parser.add_argument("--pairs-csv", type=str, default=str(default_pairs_csv), help="Path to metadata/pairs.csv")
    parser.add_argument("--assignment-csv", type=str, default=str(default_assign_csv), help="Path to assignment.csv")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], help="UAV-CB split")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional max frames to process (0 = all)")
    parser.add_argument("--data-yaml", type=str, default=None, help="Optional dataset.yaml for 3-channel YOLO validation")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference input size (640, 512, 416)")
    parser.add_argument("--conf", type=float, default=0.20, help="Confidence threshold")
    parser.add_argument("--drone-class-id", type=int, default=0, help="Class ID for drones (0 for UAV-CB)")
    parser.add_argument("--display", action="store_true", help="Show live video window directly on HDMI monitor")
    parser.add_argument("--stream", action="store_true", help="Enable live MJPEG browser preview on port 5000")
    parser.add_argument("--skip-val", action="store_true", help="Skip mAP/Precision/Recall validation step")
    parser.add_argument("--out-dir", type=str, default="eval_results_fusion_test", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    display_active = args.display
    if display_active:
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            os.environ["DISPLAY"] = ":0"
        print(f"[INFO] HDMI Display enabled (DISPLAY={os.environ.get('DISPLAY')}). Press 'q' or ESC on window to stop.")

    model_dir = args.model_dir or auto_locate_hailo_model_dir()
    model_path = Path(model_dir)
    channels = 3
    if model_path.is_dir():
        model_file = next(model_path.glob("*.hef"))
        model_size_mb = round(model_file.stat().st_size / (1024 * 1024), 2)
        meta_file = model_path / "metadata.yaml"
        if meta_file.is_file():
            meta = yaml.safe_load(meta_file.read_text()) or {}
            channels = int(meta.get("channels", 3))
    else:
        model_file = model_path
        model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
        if "fusion" in model_path.name.lower():
            channels = 4

    modality = infer_modality_from_path(model_path, channels) if args.modality == "auto" else args.modality
    if modality == "fusion":
        channels = 4
    else:
        channels = 3

    suffix = model_file.suffix.lower()
    if suffix == ".hef":
        backend = "hailo8_hef"
        runner = HailoNativeRunner(model_file, imgsz=args.imgsz, conf=args.conf, modality=modality)
        model = None
    elif suffix == ".onnx":
        backend = "onnx_cpu"
        runner = OnnxCpuRunner(model_file, imgsz=args.imgsz, conf=args.conf, modality=modality)
        model = None
    elif suffix == ".pt":
        backend = "pytorch_cpu"
        runner = PyTorchCpuRunner(model_file, imgsz=args.imgsz, conf=args.conf, modality=modality)
        model = None
    else:
        backend = "ultralytics_generic"
        runner = None
        model = YOLO(model_dir, task="detect")

    print(f"[INFO] Loading Model: {model_dir} ({model_size_mb} MB | backend={backend} | modality={modality} | channels={channels})")

    if args.stream:
        srv = ThreadingHTTPServer(("0.0.0.0", 5000), MJPEGHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print("[INFO] Live stream enabled at http://localhost:5000/")

    cam = CameraSimulator(
        args.source,
        pairs_csv=args.pairs_csv,
        assignment_csv=args.assignment_csv,
        split=args.split,
        dummy_frames=300,
    )
    total_target = min(len(cam), args.max_frames) if args.max_frames > 0 else len(cam)
    print(f"[INFO] Camera Simulator Mode: {cam.mode} ({total_target}/{len(cam)} frames)")

    # Warmup (15 frames on Hailo-8, 3 frames on CPU to keep startup snappy)
    warmup_iters = 15 if backend == "hailo8_hef" else 3
    warmup_rgb = np.zeros((512, 640, 3), dtype=np.uint8)
    warmup_ir = np.zeros((512, 640), dtype=np.uint8)
    for _ in range(warmup_iters):
        if runner is not None:
            runner.infer_and_track(warmup_rgb, warmup_ir, persist=False)
        else:
            model.track(warmup_rgb, imgsz=args.imgsz, conf=args.conf, persist=False, tracker=args.tracker, verbose=False)

    profiler = ResourceProfiler(interval=0.1)
    profiler.start()

    mot_lines = []
    all_preds = []
    all_gts = []
    e2e_latencies_ms = []
    pre_ms_list, infer_ms_list, post_ms_list = [], [], []
    frame_idx = 0
    window_name = f"Pi 5 {backend} ({modality}) Evaluation"

    t_run_start = time.perf_counter()
    try:
      while True:
        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break
        ret, rgb_bgr, ir_gray, sample_meta = cam.read()
        if not ret:
            break
        frame_idx += 1

        gt_box = None
        if sample_meta:
            if modality == "rgb":
                if sample_meta.get("rgb_in_frame", 1):
                    gt_box = sample_meta.get("gt_rgb_xyxy", sample_meta.get("gt_xyxy"))
            else:
                gt_box = sample_meta.get("gt_ir_xyxy", sample_meta.get("gt_xyxy"))
            if gt_box is not None:
                all_gts.append({"frame_idx": frame_idx, "box": np.array(gt_box, dtype=np.float32)})

        t0 = time.perf_counter()
        if runner is not None:
            xyxy, confs, ids, speed = runner.infer_and_track(rgb_bgr, ir_gray, persist=not cam.mode.startswith("uavcb_"))
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            pre_ms_list.append(speed["preprocess"])
            infer_ms_list.append(speed["inference"])
            post_ms_list.append(speed["postprocess"])
        else:
            results = model.track(
                rgb_bgr,
                imgsz=args.imgsz,
                conf=args.conf,
                persist=True,
                tracker=args.tracker,
                verbose=False,
            )
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            r = results[0]
            if hasattr(r, "speed") and r.speed:
                pre_ms_list.append(r.speed.get("preprocess", 0.0))
                infer_ms_list.append(r.speed.get("inference", 0.0))
                post_ms_list.append(r.speed.get("postprocess", 0.0))
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                ids = r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else np.full(len(xyxy), -1)
            else:
                xyxy, confs, ids = np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)

        e2e_latencies_ms.append(e2e_ms)

        for (x1, y1, x2, y2), conf, tid in zip(xyxy, confs, ids):
            w, h = x2 - x1, y2 - y1
            mot_lines.append(f"{frame_idx},{tid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1\n")
            all_preds.append({"frame_idx": frame_idx, "box": np.array([x1, y1, x2, y2], dtype=np.float32), "score": float(conf)})

        if frame_idx % 100 == 0 or frame_idx == total_target:
            print(f"  [{backend} | {modality}] {frame_idx}/{total_target} frames | last={e2e_ms:.1f} ms")

        if args.stream or display_active:
            if modality == "ir" and ir_gray is not None:
                annotated = cv2.applyColorMap(ir_gray, cv2.COLORMAP_INFERNO)
            else:
                annotated = rgb_bgr.copy() if runner is not None else r.plot()
            if runner is not None:
                disp_h, disp_w = annotated.shape[:2]
                ir_h, ir_w = ir_gray.shape[:2] if ir_gray is not None else (512, 640)
                sx, sy = disp_w / float(ir_w), disp_h / float(ir_h)
                for (x1, y1, x2, y2), conf, tid in zip(xyxy, confs, ids):
                    dx1, dy1, dx2, dy2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
                    cv2.rectangle(annotated, (dx1, dy1), (dx2, dy2), (0, 255, 0), 2)
                    cv2.putText(
                        annotated,
                        f"UAV #{tid} {conf:.2f}",
                        (dx1, max(dy1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                    )
                if gt_box is not None:
                    gx1, gy1, gx2, gy2 = gt_box
                    cv2.rectangle(annotated, (int(gx1 * sx), int(gy1 * sy)), (int(gx2 * sx), int(gy2 * sy)), (255, 0, 0), 2)

            fps_now = 1000.0 / max(e2e_ms, 1e-3)
            cv2.putText(
                annotated,
                f"{backend} ({modality}) | {fps_now:.1f} FPS ({e2e_ms:.1f} ms) | {frame_idx}/{total_target}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (0, 255, 0),
                2,
            )
            if args.stream:
                FRAME_BUFFER.update(annotated)
            if display_active:
                try:
                    cv2.imshow(window_name, annotated)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        print("\n[INFO] Stopped early by user.")
                        break
                except cv2.error as e:
                    print(f"\n[WARN] cv2.imshow failed ({e}). Falling back to terminal/stream mode.")
                    display_active = False

    finally:
      total_elapsed_s = time.perf_counter() - t_run_start
      cam.release()
      if runner is not None:
          runner.close()
    if display_active:
        cv2.destroyAllWindows()
    sys_metrics = profiler.stop()

    mot_file = out_dir / "tracks_mot.txt"
    mot_file.write_text("".join(mot_lines))

    e2e_fps = frame_idx / max(total_elapsed_s, 1e-6)
    summary = {
        "model_dir": model_dir,
        "backend": backend,
        "modality": modality,
        "model_size_mb": model_size_mb,
        "input_channels": channels,
        "source_mode": cam.mode,
        "frames_processed": frame_idx,
        "target_source_fps": 15.0,
        "meets_15fps_realtime": bool(e2e_fps >= 15.0),
        "e2e_fps": round(e2e_fps, 2),
        "e2e_mean_ms": round(float(np.mean(e2e_latencies_ms)), 2) if e2e_latencies_ms else 0.0,
        "e2e_p95_ms": round(float(np.percentile(e2e_latencies_ms, 95)), 2) if e2e_latencies_ms else 0.0,
        "stage_preprocess_ms": round(float(np.mean(pre_ms_list)), 2) if pre_ms_list else 0.0,
        "stage_infer_ms": round(float(np.mean(infer_ms_list)), 2) if infer_ms_list else 0.0,
        "stage_post_track_ms": round(float(np.mean(post_ms_list)), 2) if post_ms_list else 0.0,
        **sys_metrics,
        "mot_tracks_file": str(mot_file),
    }

    # --- STEP B: TEST-SET DETECTION ACCURACY ---
    if not args.skip_val:
        if all_gts:
            op_conf = max(args.conf, 0.25)
            det_metrics, curve_data = compute_uavcb_detection_metrics(all_preds, all_gts, op_conf=op_conf)
            summary.update(det_metrics)
            if curve_data:
                curve_path = out_dir / "pr_curve_data.json"
                curve_path.write_text(json.dumps(curve_data, indent=2))
                save_pr_f1_plot(curve_data, summary, out_dir / "pr_f1_curve.png")
        elif args.data_yaml and model is not None:
            try:
                model.predictor.model.backend.stack.close()
            except Exception:
                pass
            del model
            gc.collect()

            print(f"\n[INFO] Running Accuracy & Confusion Matrix Validation against: {args.data_yaml}")
            val_model = YOLO(model_dir, task="detect")
            metrics = val_model.val(
                data=args.data_yaml,
                imgsz=args.imgsz,
                conf=args.conf,
                batch=1,
                plots=True,
                project=str(out_dir),
                name="val_plots",
                exist_ok=True,
            )
            summary["all_classes_mAP50"] = round(float(metrics.box.map50), 4)
            summary["all_classes_mAP50_95"] = round(float(metrics.box.map), 4)
            summary["all_classes_precision"] = round(float(metrics.box.mp), 4)
            summary["all_classes_recall"] = round(float(metrics.box.mr), 4)

    report_path = out_dir / "pi5_benchmark_report.json"
    report_path.write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 68)
    print("RASPBERRY PI 5 (8GB) PERFORMANCE & TEST-SET ACCURACY SUMMARY")
    print("=" * 68)
    for k, v in summary.items():
        if k != "confusion_matrix_raw":
            print(f"  {k:<26}: {v}")
    print("=" * 68)
    print(f"[INFO] Full JSON report saved to: {report_path}")


if __name__ == "__main__":
    main()