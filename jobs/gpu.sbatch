#!/bin/bash -l
# Run any script on one A100:   sbatch jobs/gpu.sbatch -m scripts.train_dino --seed 0
# Flags before this file override the ones below:   sbatch -t 00:30:00 -J pilot jobs/gpu.sbatch ...
#SBATCH --job-name=gpu
#SBATCH --partition=amperenodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
source ~/.cheaha_env.sh
export PYTHONUNBUFFERED=1  # show prints in the log at once
nvidia-smi --query-gpu=name --format=csv,noheader
uv run --no-default-groups --group gpu python "$@"
