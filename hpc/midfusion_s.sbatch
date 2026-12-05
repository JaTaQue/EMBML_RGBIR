#!/bin/bash
# Mid-fusion YOLO26s on UAV-CB: build the start model from the trained IR-only s model (IR path, neck, head) and the pretrained
# YOLO26s backbone (RGB path), then train 60 epochs with the same recipe as the n model. Run from ~/ias0360/EMBML_RGBIR:
#   sbatch hpc/midfusion_s.sbatch <seed>
# Needs runs/ir_s_uavcb_sgd_e60_s<seed> (seeds 0 and 1 exist). The time limit caps the cost (90 min = about 0.9 EUR).
#SBATCH --account=course_ias0360
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=midS
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
SEED=$1
cd ~/ias0360/EMBML_RGBIR
echo "job $SLURM_JOB_ID on $(hostname) seed $SEED"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
RUN=midfusion_s_uavcb_sgd_sh24_e60_s${SEED}
INIT=weights/midfusion_s_uavcb_s${SEED}.pt
DATA=$HOME/ias0360/data/uav-cb/fusion/fusion.yaml
UV="$HOME/.local/bin/uv run --project ../project --frozen python"
$UV tools/make_midfusion_init.py --ir runs/ir_s_uavcb_sgd_e60_s${SEED}/weights/best.pt --rgb weights/yolo26s.pt --out $INIT
printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%F_%H:%M)" "$SLURM_JOB_ID" "$RUN" "$DATA" "midfusion s, seed $SEED" >> logs/jobs.tsv
$UV tools/train.py --data-yaml "$DATA" --model "$INIT" --name "$RUN" --midfusion --aug-combo "shift=24" \
    workers=$((SLURM_CPUS_PER_TASK / 2)) imgsz=640 batch=16 seed=$SEED deterministic=True patience=0 save_period=5 \
    hsv_h=0 hsv_s=0 hsv_v=0 optimizer=SGD lr0=0.01 epochs=60
