#!/bin/bash
# Train with tools/train.py on the TalTech HPC. Run from ~/ias0360/EMBML_RGBIR:
#   sbatch hpc/train.sbatch <data yaml> <model> <run name> [key=value ...]
# An existing run name is refused by tools/train.py, so results are never overwritten.
#SBATCH --account=course_ias0360
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=embml
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
DATA_YAML=$1
MODEL=$2
RUN_NAME=$3
shift 3
cd ~/ias0360/EMBML_RGBIR
echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%F_%H:%M)" "$SLURM_JOB_ID" "$RUN_NAME" "$DATA_YAML" "$*" >> logs/jobs.tsv
~/.local/bin/uv run --project ../project --frozen python tools/train.py \
    --data-yaml "$DATA_YAML" --model "$MODEL" --name "$RUN_NAME" \
    workers=$((SLURM_CPUS_PER_TASK / 2)) "$@"
