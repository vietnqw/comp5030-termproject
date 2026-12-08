# DINO + TokenCut at small scale

A re-implementation of **DINO** (Caron et al., ICCV 2021) and **TokenCut** (Wang et al., CVPR 2022).
It tests whether DINO's object-segmenting attention still appears when DINO is trained on Imagenette
(9,469 images) with one GPU. The plan and the reasons for each choice are in `research-and-plan.md`.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Paths and jobs follow
[cheaha-setup](https://github.com/vietnqw/cheaha-setup).

```bash
uv sync                                     # laptop: CPU torch
uv run pytest                               # CPU only, no downloads
```

On Cheaha, clone the repository, run `cheaha init` once, then submit jobs from the project root:

```bash
sbatch jobs/cpu.sbatch download_data.py     # datasets + official weights, once
bash scripts/submit_all.sh                  # every experiment, chained with dependencies
```

Every script runs as a job, never on the login node: `sbatch jobs/gpu.sbatch <script>.py [args]`,
or `jobs/cpu.sbatch`. Datasets go to `data/datasets/`, results to `data/results/<name>.json`,
figures to `data/figures/`, and training runs to `scratch/runs/<name>/` (`log.jsonl`, `checkpoint.pth`).
VOC07 comes from the official server through torchvision; if that fails, put `VOCdevkit/VOC2007`
into `data/datasets/` by hand.

## Files

| File | What it does |
|---|---|
| `dinosmall/data.py` | Multi-crop augmentation, Imagenette, Pet and VOC07 datasets |
| `dinosmall/models.py` | timm ViT, DINO head, multi-crop wrapper, `load_backbone` |
| `dinosmall/loss.py` | DINO loss with centering and teacher-temperature warm-up |
| `dinosmall/attention.py` | Last-layer [CLS] attention and keys; the mask that keeps 60% of the attention mass |
| `dinosmall/tokencut.py` | TokenCut: patch graph, Normalized Cut, seed box |
| `dinosmall/discovery.py` | Runs both of the above on one image |
| `dinosmall/metrics.py` | Jaccard, box IoU / CorLoc, weighted k-NN, linear probe |
| `train_dino.py` | DINO training (resumes from `checkpoint.pth`) |
| `train_supervised.py` | Supervised ViT baseline |
| `eval_cls.py` | k-NN and linear accuracy on Imagenette val |
| `eval_discovery.py` | Pet Jaccard and CorLoc, VOC07 CorLoc |
| `visualize.py`, `plot_results.py` | Poster figures, results table, training curves |
| `download_data.py` | Downloads datasets and official weights once |
| `jobs/gpu.sbatch`, `jobs/cpu.sbatch` | Run any script as a SLURM job |
| `scripts/submit_all.sh` | Submits every experiment E0–E10 |
| `scripts/evaluate.sh` | All evaluations for one backbone |

## Backbones for evaluation

`--backbone` takes one of:
- `official`: the released DINO ViT-S/16 weights (timm `vit_small_patch16_224.dino`)
- `random`: an untrained ViT
- a checkpoint from `train_dino.py`, `train_supervised.py` or the official DINO repo

## Quick check

```bash
sbatch -t 00:30:00 jobs/gpu.sbatch train_dino.py --out scratch/runs/smoke --data fake --epochs 2 --batch_size 8 --eval_every 1
sbatch -t 00:30:00 jobs/gpu.sbatch eval_discovery.py --backbone official --name smoke --dataset pet --max_images 50
```

## E2: official DINO code on the same data

Not in `submit_all.sh`: the official repo was written for PyTorch 1.7 and may need small fixes.

```bash
git clone https://github.com/facebookresearch/dino external/dino
sbatch jobs/gpu.sbatch external/dino/main_dino.py --arch vit_small --patch_size 16 \
  --data_path data/datasets/imagenette2-320/train --output_dir scratch/runs/E2_official_code \
  --epochs 200 --batch_size_per_gpu 64 --local_crops_number 6 \
  --teacher_temp 0.07 --warmup_teacher_temp_epochs 30 --use_fp16 true --num_workers 8
sbatch jobs/gpu.sbatch bash scripts/evaluate.sh E2_official_code scratch/runs/E2_official_code/checkpoint.pth
```

## Defaults and where they differ from the paper

Defaults follow the official `main_dino.py` or the paper:
- K = 65,536
- student temperature 0.1; teacher temperature warm-up 0.04 → 0.07 over 30 epochs
- teacher momentum 0.996 → 1, center momentum 0.9
- AdamW, lr 5e-4 × batch/256, weight decay 0.04 → 0.4, gradient clipping 3.0
- last layer frozen for epoch 1
- global crops (0.4, 1) at 224 px, local crops (0.05, 0.4) at 96 px
- 6 local crops (the paper's setting; the code's default is 8)

Deliberate differences:
- **One GPU, batch 64, 200 epochs, Imagenette 320px** instead of ImageNet on 16 GPUs.
- **Linear probe**: features are extracted once, without augmentation. This is a shortcut; it is noted in `metrics.py`.
- **Pet boxes** for CorLoc come from the trimap mask (whole animal), because Pet only ships head boxes.
- **Pet images** are resized so the longer side is at most 480 px. VOC07 is used at full size, like LOST and TokenCut.

If DINO training is unstable, fall back in this order:
1. `--global_size 160 --local_size 64`
2. `--arch vit_tiny_patch16_224`
3. `--no-fp16`
