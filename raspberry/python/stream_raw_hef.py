import time
from pathlib import Path
import cv2
import numpy as np
import psutil
from flask import Flask, Response
from hailo_platform import VDevice, HailoSchedulingAlgorithm, FormatType

# 1. Auto-locate your standalone .hef file
PROJECT_ROOT = Path(__file__).resolve().parents[3]
hef_matches = list(PROJECT_ROOT.rglob("*.hef"))
if not hef_matches:
    raise FileNotFoundError(f"No .hef file found under {PROJECT_ROOT}")

HEF_PATH = str(hef_matches[0])
VIDEO_SOURCE = 0          # 0 for USB camera, or path to an .mp4 video file
CONF_THRESH = 0.20        # Adjusted for YOLO26 INT8 score shift
CLASS_NAMES = [f"class_{i}" for i in range(10)]  # Optional: replace with your class names

app = Flask(__name__)
proc = psutil.Process()


def letterbox(img: np.ndarray, new_shape=(640, 640)):
    """Resizes image with padding to match 640x640 NPU input without distortion."""
    h, w = img.shape[:2]
    scale = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((new_shape[0], new_shape[1], 3), 114, dtype=np.uint8)
    pad_w = (new_shape[1] - nw) // 2
    pad_h = (new_shape[0] - nh) // 2
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    return canvas, scale, pad_w, pad_h


def decode_hailo_detections(raw_outputs: dict, orig_shape, scale: float, pad_w: int, pad_h: int):
    """
    Decodes Hailo NMS/end-to-end output tensors into (x1, y1, x2, y2, score, class_id).
    Hailo fused NMS outputs normalized [ymin, xmin, ymax, xmax, score] per class.
    """
    orig_h, orig_w = orig_shape[:2]
    detections = []

    for out_tensor in raw_outputs.values():
        arr = np.squeeze(out_tensor)
        # Case A: Hailo fused-NMS output shape (num_classes, max_bboxes, 5)
        if arr.ndim == 3 and arr.shape[-1] == 5:
            for cls_id in range(arr.shape[0]):
                for det in arr[cls_id]:
                    ymin, xmin, ymax, xmax, score = det
                    if score < CONF_THRESH:
                        continue
                    # Convert normalized [0..1] yxyx -> 640x640 -> original frame xyxy
                    x1 = int(((xmin * 640.0) - pad_w) / scale)
                    y1 = int(((ymin * 640.0) - pad_h) / scale)
                    x2 = int(((xmax * 640.0) - pad_w) / scale)
                    y2 = int(((ymax * 640.0) - pad_h) / scale)
                    detections.append((
                        max(0, x1), max(0, y1),
                        min(orig_w, x2), min(orig_h, y2),
                        float(score), cls_id
                    ))
        # Case B: End-to-end YOLO26 postprocessed shape (N, 6) -> [x1, y1, x2, y2, score, cls_id]
        elif arr.ndim == 2 and arr.shape[-1] == 6:
            for det in arr:
                x1, y1, x2, y2, score, cls_id = det
                if score < CONF_THRESH:
                    continue
                x1 = int((x1 - pad_w) / scale)
                y1 = int((y1 - pad_h) / scale)
                x2 = int((x2 - pad_w) / scale)
                y2 = int((y2 - pad_h) / scale)
                detections.append((
                    max(0, x1), max(0, y1),
                    min(orig_w, x2), min(orig_h, y2),
                    float(score), int(cls_id)
                ))

    return detections


def generate_frames():
    params = VDevice.create_params()
    params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {VIDEO_SOURCE}")

    with VDevice(params) as vdevice:
        infer_model = vdevice.create_infer_model(HEF_PATH)
        infer_model.set_batch_size(1)
        infer_model.input().set_format_type(FormatType.UINT8)
        for out in infer_model.outputs:
            out.set_format_type(FormatType.FLOAT32)

        with infer_model.configure() as configured_model:
            bindings = configured_model.create_bindings()
            in_h, in_w, _ = infer_model.input().shape

            out_buffers = {}
            for out in infer_model.outputs:
                buf = np.empty(out.shape, dtype=np.float32)
                bindings.output(out.name).set_buffer(buf)
                out_buffers[out.name] = buf

            psutil.cpu_percent(interval=None)
            prev_t = time.perf_counter()

            while True:
                ret, frame_bgr = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                # Preprocess BGR -> RGB 640x640 UINT8
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                inp_img, scale, pad_w, pad_h = letterbox(frame_rgb, (in_h, in_w))
                bindings.input().set_buffer(np.ascontiguousarray(inp_img))

                # Execute on Hailo-8 NPU
                configured_model.run([bindings], 10000)

                # Decode boxes & draw on original BGR frame
                dets = decode_hailo_detections(out_buffers, frame_bgr.shape, scale, pad_w, pad_h)
                for x1, y1, x2, y2, score, cls_id in dets:
                    label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"id:{cls_id}"
                    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame_bgr,
                        f"{label} {score:.2f}",
                        (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                    )

                # Overlay NPU FPS, CPU %, and RAM
                now = time.perf_counter()
                fps = 1.0 / max(now - prev_t, 1e-6)
                prev_t = now
                cpu_pct = psutil.cpu_percent(interval=None)
                ram_mb = proc.memory_info().rss / (1024 * 1024)
                cv2.putText(
                    frame_bgr,
                    f"Raw HEF NPU | FPS: {fps:.1f} | CPU: {cpu_pct:.0f}% | RAM: {ram_mb:.0f}MB",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )

                ok, jpg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"


@app.route("/")
def index():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    print(f"Streaming raw HEF on Hailo-8 NPU: {HEF_PATH}")
    print("Open in your browser: http://<RASPBERRY_PI_IP>:5000/")
    app.run(host="0.0.0.0", port=5000, threaded=True)