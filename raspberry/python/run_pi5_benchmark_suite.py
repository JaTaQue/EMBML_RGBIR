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
    parser.add_argument("--conf", type=float, default=0.01, help="Detection threshold for full PR curve (operating F1 is still reported at 0.25)")
    parser.add_argument(
        "--cpu-max-frames",
        type=int,
        default=0,
        help="Optional frame cap for slow CPU (.onnx/.pt) runs (0 = full split for exact test mAP)",
    )
    parser.add_argument("--plot-only", action="store_true", help="Skip running models; regenerate table & comparison plots from existing outputs")
    parser.add_argument("--out-root", type=str, default="eval_results/pi5_benchmark_suite")
    args = parser.parse_args()

    allowed_groups = set(args.only.split("+")) if args.only != "all" else {"hef", "onnx", "pt"}
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    results = []
    curves = {}
    for run_id, group, modality, rel_path in MODELS_SPEC:
        if group not in allowed_groups:
            continue
        run_out = out_root / run_id
        report_file = run_out / "pi5_benchmark_report.json"
        curve_file = run_out / "pr_curve_data.json"

        if not args.plot_only:
            model_path = repo_root / rel_path
            if not model_path.exists():
                print(f"[SKIP] {run_id}: not found at {model_path}")
                continue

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
            if proc.returncode != 0 or not report_file.is_file():
                print(f"[WARN] {run_id} failed (exit={proc.returncode}). Continuing with remaining models...")
                continue

        if not report_file.is_file():
            continue

        data = json.loads(report_file.read_text())
        data["run_id"] = run_id
        results.append(data)
        if curve_file.is_file():
            curves[run_id] = json.loads(curve_file.read_text())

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
        "drone_best_f1",
        "drone_best_f1_conf",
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
        "| Run | Backend | Modality | Size (MB) | Frames | Infer (ms) | E2E (ms) | E2E FPS | CPU (%) | Peak RAM (MB) | Temp (C) | mAP@50 | mAP@50:95 | Peak F1 | F1@0.25 | Prec | Rec |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r.get('run_id')} | {r.get('backend')} | {r.get('modality')} | "
            f"{fmt(r.get('model_size_mb'), 2)} | {r.get('frames_processed', '-')} | "
            f"{fmt(r.get('stage_infer_ms'), 2)} | {fmt(r.get('e2e_mean_ms'), 2)} | "
            f"**{fmt(r.get('e2e_fps'), 2)}** | {fmt(r.get('avg_cpu_pct'), 1)} | "
            f"{fmt(r.get('peak_ram_mb'), 1)} | {fmt(r.get('peak_soc_temp_c'), 1)} | "
            f"**{fmt(r.get('drone_mAP50'), 4)}** | {fmt(r.get('drone_mAP50_95'), 4)} | "
            f"**{fmt(r.get('drone_best_f1'), 4)}** | {fmt(r.get('drone_f1_score'), 4)} | "
            f"{fmt(r.get('drone_precision'), 4)} | {fmt(r.get('drone_recall'), 4)} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    md_path = out_root / "comparison_table.md"
    md_path.write_text(md_text)

    print("\n" + md_text)
    print(f"[SUITE] Saved Markdown table: {md_path}")
    print(f"[SUITE] Saved CSV table     : {csv_path}")

    generate_comparison_plots(results, curves, out_root)


def generate_comparison_plots(results: list[dict], curves: dict[str, dict], out_root: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[WARN] matplotlib not installed; skipping comparison plots.")
        return

    # 1. Overlaid Precision-Recall Curves with Iso-F1 contours
    if curves:
        fig, ax = plt.subplots(figsize=(9.2, 6.6), dpi=180)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#fbfcfe")

        r_grid = np.linspace(0.01, 1.0, 200)
        for f_val in (0.2, 0.4, 0.6, 0.8, 0.9):
            p_iso = (f_val * r_grid) / np.maximum(2.0 * r_grid - f_val, 1e-6)
            valid = (p_iso >= 0.0) & (p_iso <= 1.0) & (2.0 * r_grid > f_val)
            if np.any(valid):
                ax.plot(r_grid[valid], p_iso[valid], linestyle="--", color="#cbd5e1", linewidth=0.85, zorder=1)
                ax.text(0.985, p_iso[valid][-1] + 0.01, f"F1={f_val:.1f}", fontsize=7.5, color="#94a3b8", ha="right")

        palette = {
            "fusion_hef": ("#15803d", "-", 2.8),
            "ir_hef": ("#ea580c", "-", 2.2),
            "rgb_hef": ("#2563eb", "-", 2.2),
            "fusion_onnx": ("#16a34a", "--", 1.8),
            "ir_onnx": ("#f97316", "--", 1.6),
            "rgb_onnx": ("#3b82f6", "--", 1.6),
            "fusion_pt": ("#14532d", ":", 1.8),
            "ir_pt": ("#9a3412", ":", 1.6),
            "rgb_pt": ("#1e3a8a", ":", 1.6),
        }

        for r in results:
            rid = r["run_id"]
            c = curves.get(rid)
            if not c or not c.get("recalls"):
                continue
            rec = np.concatenate(([0.0], np.array(c["recalls"], dtype=np.float32)))
            prec = np.concatenate(([c["precisions"][0]], np.array(c["precisions"], dtype=np.float32)))
            color, ls, lw = palette.get(rid, ("#475569", "-", 1.8))
            lbl = (
                f"{rid:<12} | AP50={c['mAP50']:.3f} | AP50:95={c['mAP50_95']:.3f} | "
                f"F1={c['best_f1']:.3f} | {r.get('e2e_fps', 0):.1f} FPS"
            )
            ax.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=lbl, zorder=3)
            ax.scatter([c["best_f1_r"]], [c["best_f1_p"]], color=color, s=36, zorder=4)

        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.03)
        ax.set_xlabel("Recall", fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Precision", fontsize=11.5, fontweight="bold")
        ax.set_title("Raspberry Pi 5 — UAV-CB Test Split Precision–Recall Comparison", fontsize=12.5, fontweight="bold", pad=12)
        ax.grid(True, linestyle=":", alpha=0.55, color="#cbd5e1")
        ax.legend(loc="lower left", prop={"family": "monospace", "size": 7.8}, framealpha=0.93)
        plt.tight_layout()
        pr_out = out_root / "comparison_pr_curves.png"
        fig.savefig(pr_out, dpi=180)
        plt.close(fig)
        print(f"[SUITE] Saved PR comparison : {pr_out}")

    # 2. Speed (E2E FPS) vs Accuracy (mAP@50, mAP@50:95, Peak F1)
    if len(results) >= 2:
        labels = [r["run_id"] for r in results]
        fps_vals = [float(r.get("e2e_fps", 0.0)) for r in results]
        map50_vals = [float(r.get("drone_mAP50", 0.0)) for r in results]
        map95_vals = [float(r.get("drone_mAP50_95", 0.0)) for r in results]
        f1_vals = [float(r.get("drone_best_f1", r.get("drone_f1_score", 0.0))) for r in results]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=180)
        fig.patch.set_facecolor("white")

        y = np.arange(len(labels))
        colors = [
            "#16a34a" if "hef" in l else ("#2563eb" if "onnx" in l else "#ea580c")
            for l in labels
        ]
        bars = ax1.barh(y, fps_vals, color=colors, alpha=0.88)
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
        ax1.invert_yaxis()
        ax1.set_xlabel("End-to-End FPS (Higher is Better)", fontsize=10.5, fontweight="bold")
        ax1.set_title("Raspberry Pi 5 Throughput (HEF vs ONNX vs PyTorch)", fontsize=11.5, fontweight="bold")
        ax1.grid(axis="x", linestyle=":", alpha=0.6)
        max_fps = max(fps_vals) if fps_vals else 1.0
        ax1.set_xlim(0, max_fps * 1.18)
        for bar, val in zip(bars, fps_vals):
            ax1.text(val + max_fps * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.1f} FPS", va="center", fontsize=8.8, fontweight="bold")

        x = np.arange(len(labels))
        w = 0.26
        ax2.bar(x - w, map50_vals, width=w, label="mAP@50", color="#15803d")
        ax2.bar(x, f1_vals, width=w, label="Peak F1", color="#2563eb")
        ax2.bar(x + w, map95_vals, width=w, label="mAP@50:95", color="#f59e0b")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=32, ha="right", fontsize=9.0, fontweight="bold")
        ax2.set_ylim(0.0, 1.08)
        ax2.set_ylabel("Score", fontsize=10.5, fontweight="bold")
        ax2.set_title("UAV-CB Test Accuracy (mAP@50, Peak F1, mAP@50:95)", fontsize=11.5, fontweight="bold")
        ax2.grid(axis="y", linestyle=":", alpha=0.6)
        ax2.legend(loc="lower right", fontsize=8.8, framealpha=0.92)

        plt.tight_layout()
        cmp_out = out_root / "comparison_speed_vs_accuracy.png"
        fig.savefig(cmp_out, dpi=180)
        plt.close(fig)
        print(f"[SUITE] Saved speed/acc plot: {cmp_out}")


if __name__ == "__main__":
    main()
