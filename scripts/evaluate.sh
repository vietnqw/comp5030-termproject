#!/usr/bin/env bash
# Evaluate one backbone on Imagenette (k-NN, linear) and Oxford Pet (Jaccard, CorLoc).
#   sbatch jobs/gpu.sbatch bash scripts/evaluate.sh <name> <backbone>
# <backbone>: official | random | path to a checkpoint. Results: data/results/<name>.json
set -euo pipefail
name=$1
backbone=$2
python eval_cls.py --backbone "$backbone" --name "$name"
python eval_discovery.py --backbone "$backbone" --name "$name" --dataset pet
