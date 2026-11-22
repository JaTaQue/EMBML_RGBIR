import os
import glob
import time
import cv2
import numpy as np
import psutil

IMAGES_ROOT = "/home/group6/Documents/group_6_RGBIR_2026/images"
TARGET_SIZE = (640, 640)
MAX_RAM_PERCENT = 80.0  # Stop preloading if system RAM hits 80% to prevent OOM freeze
DECODE_IN_RAM = False   # False = store raw file bytes in RAM (tests cv2.imdecode + resize + fusion)
                        # True  = store decoded images in RAM (tests pure resize + fusion, uses much more RAM)

def preload_all_sequences(root_dir: str):
    """Scans all subfolders in images/ and loads paired 00/01 frames into RAM."""
    sequences = sorted([
        os.path.join(root_dir, d) for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ])

    extensions = ('*.jpg', '*.png', '*.bmp', '*.jpeg')
    ram_sequences = []
    total_pairs = 0

    print(f"[Preload] Found {len(sequences)} sequence folders in {root_dir}")

    for seq_path in sequences:
        seq_name = os.path.basename(seq_path)
        rgb_dir = os.path.join(seq_path, "00")
        ir_dir = os.path.join(seq_path, "01")

        if not (os.path.exists(rgb_dir) and os.path.exists(ir_dir)):
            print(f"[Skip] {seq_name} missing '00' or '01' subfolders.")
            continue

        rgb_files, ir_files = [], []
        for ext in extensions:
            rgb_files.extend(glob.glob(os.path.join(rgb_dir, ext)))
            ir_files.extend(glob.glob(os.path.join(ir_dir, ext)))

        rgb_files.sort()
        ir_files.sort()
        num_frames = min(len(rgb_files), len(ir_files))

        if num_frames == 0:
            continue

        seq_data = []
        aborted_due_to_ram = False

        for i in range(num_frames):
            # Check RAM safety threshold every 50 frames
            if i % 50 == 0 and psutil.virtual_memory().percent >= MAX_RAM_PERCENT:
                print(f"[Warning] RAM reached {MAX_RAM_PERCENT}%. Stopping preload at {total_pairs} total frame pairs.")
                aborted_due_to_ram = True
                break

            if DECODE_IN_RAM:
                rgb_item = cv2.imread(rgb_files[i])
                ir_item = cv2.imread(ir_files[i], cv2.IMREAD_GRAYSCALE)
            else:
                with open(rgb_files[i], "rb") as f:
                    rgb_item = np.frombuffer(f.read(), dtype=np.uint8)
                with open(ir_files[i], "rb") as f:
                    ir_item = np.frombuffer(f.read(), dtype=np.uint8)

            seq_data.append((rgb_item, ir_item))
            total_pairs += 1

        if seq_data:
            ram_sequences.append((seq_name, seq_data))
            print(f"  -> Loaded {seq_name}: {len(seq_data)} pairs | RAM: {psutil.virtual_memory().percent:.1f}%")

        if aborted_due_to_ram:
            break

    return ram_sequences, total_pairs


def run_benchmark():
    ram_sequences, total_pairs = preload_all_sequences(IMAGES_ROOT)
    if total_pairs == 0:
        print("[Error] No frame pairs loaded.")
        return

    ram_used_gb = psutil.virtual_memory().used / 1e9
    print(f"\n[Benchmark] Starting uncapped throughput test across {total_pairs} frame pairs...")
    print(f"[Benchmark] Mode: {'Pre-decoded Arrays' if DECODE_IN_RAM else 'Raw Compressed Bytes in RAM'}")
    print(f"[Benchmark] Current RAM Used: {ram_used_gb:.2f} GB ({psutil.virtual_memory().percent:.1f}%)\n")

    cpu_samples = []
    psutil.cpu_percent(interval=None)  # Warmup

    processed_frames = 0
    bench_start = time.perf_counter()

    for seq_name, frames in ram_sequences:
        for rgb_item, ir_item in frames:
            # 1. Decode (if stored as raw bytes)
            if DECODE_IN_RAM:
                frame_rgb = rgb_item
                frame_ir = ir_item
            else:
                frame_rgb = cv2.imdecode(rgb_item, cv2.IMREAD_COLOR)
                frame_ir = cv2.imdecode(ir_item, cv2.IMREAD_GRAYSCALE)

            # 2. Resize & Stack into 4-channel tensor [H, W, 4]
            rgb_resized = cv2.resize(frame_rgb, TARGET_SIZE)
            ir_resized = cv2.resize(frame_ir, TARGET_SIZE)
            ir_channel = np.expand_dims(ir_resized, axis=-1)
            fused_4ch = np.concatenate([rgb_resized, ir_channel], axis=-1)

            processed_frames += 1

            # Sample CPU every 100 frames to avoid psutil overhead skewing FPS
            if processed_frames % 100 == 0:
                cpu_samples.append(psutil.cpu_percent(interval=None))

    total_elapsed = time.perf_counter() - bench_start
    max_fps = processed_frames / total_elapsed
    avg_latency_ms = (total_elapsed / processed_frames) * 1000.0
    avg_cpu = sum(cpu_samples) / len(cpu_samples) if cpu_samples else psutil.cpu_percent(interval=None)

    print("==========================================")
    print("       RASPBERRY PI 5 BENCHMARK RESULTS   ")
    print("==========================================")
    print(f"Total Sequences Tested : {len(ram_sequences)}")
    print(f"Total Frame Pairs      : {processed_frames}")
    print(f"Total Elapsed Time     : {total_elapsed:.2f} s")
    print(f"Max Uncapped FPS       : {max_fps:.2f} FPS")
    print(f"Avg Frame Latency      : {avg_latency_ms:.2f} ms/frame")
    print(f"Average CPU Usage      : {avg_cpu:.1f}%")
    print(f"Peak RAM Usage         : {psutil.virtual_memory().percent:.1f}% ({psutil.virtual_memory().used / 1e9:.2f} GB)")
    print("==========================================")


if __name__ == "__main__":
    run_benchmark()