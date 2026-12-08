#!/usr/bin/env bash
# Submit every experiment (research-and-plan.md section 7) as SLURM jobs with dependencies.
# Run from the repository root on Cheaha:  bash scripts/submit_all.sh
# Training jobs resume from scratch/runs/<name>/checkpoint.pth, so a job that hits its
# time limit is finished by submitting the same command again.
set -euo pipefail
mkdir -p logs

submit() {  # prints the job id
  local id
  id=$(sbatch --parsable "$@")
  echo "${id%%;*}"
}

# Datasets, official weights and the uv environment, once, before any GPU job.
prep=$(submit --job-name=prep jobs/cpu.sbatch download_data.py)
echo "prep: $prep"

evals=()
evaluate() {  # evaluate <name> <backbone> [dependency]
  local id
  id=$(submit --dependency="afterok:${3:-$prep}" --job-name="eval-$1" --time=03:00:00 \
    jobs/gpu.sbatch bash scripts/evaluate.sh "$1" "$2")
  evals+=("$id")
  echo "eval $1: $id"
}

train() {  # train <name> <script> [args]: train, then evaluate the final checkpoint
  local name=$1 script=$2 id
  shift 2
  id=$(submit --dependency="afterok:$prep" --job-name="$name" jobs/gpu.sbatch "$script" --out "scratch/runs/$name" "$@")
  echo "train $name: $id"
  evaluate "$name" "scratch/runs/$name/checkpoint.pth" "$id"
}

# E0: official DINO weights. VOC07 CorLoc must be close to 68.8 (TokenCut README).
voc=$(submit --dependency="afterok:$prep" --job-name=E0-voc07 --time=03:00:00 \
  jobs/gpu.sbatch eval_discovery.py --backbone official --name E0_official --dataset voc07)
evals+=("$voc")
echo "E0 voc07: $voc"
evaluate E0_official official
# E4: untrained ViT, the floor
evaluate E4_random random

# E1 main run, E3 supervised baseline
train E1_dino train_dino.py --epochs 200
train E3_supervised train_supervised.py --epochs 200

# E5-E9 ablations at 100 epochs, with their 100-epoch reference
train E1_dino_100ep     train_dino.py --epochs 100
train E5_no_momentum    train_dino.py --epochs 100 --momentum_teacher 0
train E6_no_centering   train_dino.py --epochs 100 --no-use_centering
train E7_teacher_temp08 train_dino.py --epochs 100 --warmup_teacher_temp 0.08 --teacher_temp 0.08
train E8_no_multicrop   train_dino.py --epochs 100 --local_crops_number 0
train E9_center_m999    train_dino.py --epochs 100 --center_momentum 0.999

# E10 table, scatter and curves; attention figure. afterany: plot whatever finished.
after_all="afterany:$(IFS=:; echo "${evals[*]}")"
plots=$(submit --dependency="$after_all" --job-name=plots --partition=express --time=00:30:00 \
  jobs/cpu.sbatch plot_results.py --runs scratch/runs/E1_dino_100ep scratch/runs/E5_no_momentum \
  scratch/runs/E6_no_centering scratch/runs/E7_teacher_temp08 scratch/runs/E8_no_multicrop scratch/runs/E9_center_m999)
figure=$(submit --dependency="$after_all" --job-name=figure --time=01:00:00 \
  jobs/gpu.sbatch visualize.py --backbones official=official ours=scratch/runs/E1_dino/checkpoint.pth \
  supervised=scratch/runs/E3_supervised/checkpoint.pth random=random)
echo "plots: $plots, figure: $figure"
