#!/bin/bash -l
# Run any script on a GPU node; sbatch flags before the script override these.
#   sbatch jobs/gpu.sbatch train_dino.py [args]
#SBATCH --job-name=gpu
#SBATCH --partition=amperenodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -eo pipefail
source ~/.cheaha_env.sh
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1  # print to the log as it happens, not when the buffer fills
# One environment for both kinds of node: the CUDA build of torch also runs on a CPU.
uv run --no-default-groups --group gpu "$@"
