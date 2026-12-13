#!/usr/bin/env python3
"""
One-command Raspberry Pi 5 benchmark suite across Hailo-8 (.hef), ONNX (.onnx), and PyTorch (.pt)
for all three UAV-CB modalities (4-Ch Fusion, 3-Ch Pure IR, 3-Ch Pure RGB).

Runs each model in a clean subprocess so HailoRT/CPU memory is fully released between runs,
and compiles a Markdown + CSV comparison table for presentation slides.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


MODELS_SPEC = [
    # (run_id, group, modality, relative_model_path)
    ("fusion_hef", "hef", "fusion", "models/fusion_uavcb_hailo_model"),
    ("ir_hef", "hef", "ir", "models/ir_uavcb_hailo_model"),
    ("rgb_hef", "hef", "rgb", "models/rgb_own_uavcb_hailo_model"),
    ("fusion_onnx", "onnx", "fusion", "models/fusion_uavcb_sgd_sh24_drop03_e60_s0_best.onnx"),
    ("ir_onnx", "onnx", "ir", "models/ir_uavcb_sgd_e60_s0_best.onnx"),
    ("rgb_onnx", "onnx", "rgb", "models/rgb_own_uavcb_e30_s0_best.onnx"),
    ("fusion_pt", "pt", "fusion", "models/fusion_uavcb_sgd_sh24_drop03_e60_s0_best.pt"),
    ("ir_pt", "pt", "ir", "models/ir_uavcb_sgd_e60_s0_best.pt"),
    ("rgb_pt", "pt", "rgb", "models/rgb_own_uavcb_e30_s0_best.pt"),
]


def fmt(val, digits=2):
    if val is None or val == "":
        return "-"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def main():
    repo_root = Path(__file__).resolve().parents[2]
    eval_script = Path(__file__).resolve().parent / "pi5_eval_pipeline_UAVCB.py"
    default_source = Path("/home/group6/Documents/group_6_RGBIR_2026/uav-cb")
    if not default_source.is_dir():
        default_source = repo_root.parent / "UAV-CB"

    parser = argparse.ArgumentParser(description="Run full Pi 5 HEF / ONNX / PyTorch benchmark suite on UAV-CB")
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "hef", "onnx", "pt", "hef+pt", "hef+onnx"],
        help="Which model groups to run (default: all)",
    )
    parser.add_argument("--source", type=str, default=str(default_source), help="UAV-CB dataset root")
    parser.add_argument("--pairs-csv", type=str, default=str(repo_root / "metadata" / "pairs.csv"))
    parser.add_argument("--assignment-csv", type=str, default=str(repo_root / "splits" / "official" / "assignment.csv"))
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument(
        "--cpu-max-frames",
        type=int,
        default=0,
        help="Optional frame cap for slow CPU (.onnx/.pt) runs (0 = full split for exact test mAP)",
    )
    parser.add_argument("--out-root", type=str, default="eval_results/pi5_benchmark_suite")
    args = parser.parse_args()

    allowed_groups = set(args.only.split("+")) if args.only != "all" else {"hef", "onnx", "pt"}
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    results = []
    for run_id, group, modality, rel_path in MODELS_SPEC:
        if group not in allowed_groups:
            continue
        model_path = repo_root / rel_path
        if not model_path.exists():
            print(f"[SKIP] {run_id}: not found at {model_path}")
            continue

        run_out = out_root / run_id
        cmd = [
            sys.executable,
            str(eval_script),
            "--model-dir",
            str(model_path),
            "--modality",
            modality,
            "--source",
            args.source,
            "--pairs-csv",
            args.pairs_csv,
            "--assignment-csv",
            args.assignment_csv,
            "--split",
            args.split,
            "--conf",
            str(args.conf),
            "--out-dir",
            str(run_out),
        ]
        if group in ("onnx", "pt") and args.cpu_max_frames > 0:
            cmd.extend(["--max-frames", str(args.cpu_max_frames)])

        print("\n" + "=" * 72)
        print(f"[SUITE] Running {run_id} ({group} | {modality}) -> {rel_path}")
        print("=" * 72)
        proc = subprocess.run(cmd)
        report_file = run_out / "pi5_benchmark_report.json"
        if proc.returncode != 0 or not report_file.is_file():
            print(f"[WARN] {run_id} failed (exit={proc.returncode}). Continuing with remaining models...")
            continue

        data = json.loads(report_file.read_text())
        data["run_id"] = run_id
        results.append(data)

    if not results:
        print("\n[WARN] No benchmark reports collected.")
        return

    # Save CSV
    csv_cols = [
        "run_id",
        "backend",
        "modality",
        "input_channels",
        "model_size_mb",
        "frames_processed",
        "stage_infer_ms",
        "e2e_mean_ms",
        "e2e_p95_ms",
        "e2e_fps",
        "avg_cpu_pct",
        "peak_ram_mb",
        "peak_soc_temp_c",
        "drone_mAP50",
        "drone_mAP50_95",
        "drone_precision",
        "drone_recall",
        "drone_f1_score",
    ]
    csv_path = out_root / "comparison_table.csv"
    with open(csv_path, "w", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=csv_cols, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    # Build Markdown table
    md_lines = [
        "# Raspberry Pi 5 Benchmark Comparison (UAV-CB Test Split)",
        "",
        "| Run | Backend | Modality | Size (MB) | Frames | Infer (ms) | E2E (ms) | E2E FPS | CPU (%) | Peak RAM (MB) | Temp (C) | mAP@50 | mAP@50:95 | Prec | Rec | F1 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r.get('run_id')} | {r.get('backend')} | {r.get('modality')} | "
            f"{fmt(r.get('model_size_mb'), 2)} | {r.get('frames_processed', '-')} | "
            f"{fmt(r.get('stage_infer_ms'), 2)} | {fmt(r.get('e2e_mean_ms'), 2)} | "
            f"**{fmt(r.get('e2e_fps'), 2)}** | {fmt(r.get('avg_cpu_pct'), 1)} | "
            f"{fmt(r.get('peak_ram_mb'), 1)} | {fmt(r.get('peak_soc_temp_c'), 1)} | "
            f"**{fmt(r.get('drone_mAP50'), 4)}** | {fmt(r.get('drone_mAP50_95'), 4)} | "
            f"{fmt(r.get('drone_precision'), 4)} | {fmt(r.get('drone_recall'), 4)} | "
            f"{fmt(r.get('drone_f1_score'), 4)} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    md_path = out_root / "comparison_table.md"
    md_path.write_text(md_text)

    print("\n" + md_text)
    print(f"[SUITE] Saved Markdown table: {md_path}")
    print(f"[SUITE] Saved CSV table     : {csv_path}")


if __name__ == "__main__":
    main()
