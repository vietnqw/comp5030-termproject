# Instructions for coding agents

COMP5030 term project: can DINO learn to locate objects when trained on a small dataset with one GPU?
Read `docs/project.md` (idea, method, questions) and `docs/plan.md` (tasks, owners, dates) first. When a task's status
changes, update it in `docs/plan.md`.

## Code style
- Write the simplest clear code that works. Every team member must be able to explain it.
- Build only what the current task needs: no extra options, classes, wrappers or config files.
- Keep one place for each piece of logic. Delete unused code.
- Comment only what the code cannot show.
- Test logic that could be silently wrong. Tests must run on a CPU without downloads.
- Make small commits with short messages.

## Files
Keep them flat, and add each one when it is needed. "Encoder" in the code is what the docs call a network.

| File | Purpose |
|---|---|
| `models.py` | ViT-S/16, `load_encoder`, `encode` |
| `data.py` | Imagenette, Oxford-IIIT Pet, VOC07 |
| `dino.py` | crops, head, loss, teacher update, schedules |
| `train_dino.py` | DINO training |
| `train_supervised.py` | supervised training |
| `tokencut.py` | TokenCut boxes, attention masks |
| `evaluate.py` | box score (CorLoc), mask IoU and 20-NN for one encoder |
| `figures.py` | tables and plots for the report |

## Method rules
- Follow the DINO and TokenCut papers. Where a setting must differ, say so in a comment with the paper's value, so that
  the report can list it.
- Keep the comparison fair: all training and scoring code reads photos through `data.py`, and gets its network from
  `models.py`.
- Save an encoder with `torch.save(vit.state_dict(), path)`. For DINO, save the teacher.

## Scoring rules
- Debug on the Oxford-IIIT Pet trainval split. Never make a decision based on its test split.
- Score the last checkpoint. Never pick one by its score.
- The correct box is the box around the animal's mask, because the boxes supplied with Oxford-IIIT Pet cover only the
  head. A predicted box is right if its IoU is at least 0.5.
- Our mask: average the attention heads and keep the patches that hold 60% of the attention. Ignore the uncertain border
  pixels when scoring.
- Record the seed, GPU model, epochs and training time of every run.
- Report only numbers this code produced, including bad ones.

## Running
- Cheaha: `git pull`, then `sbatch jobs/gpu.sbatch <script>.py [args]` from the project root. Never compute
  on the login node.
- Tests: `sbatch jobs/gpu.sbatch -m pytest` on Cheaha, or `uv run pytest` on a laptop. The laptop command installs
  PyTorch, so ask before the first time.
- Use relative paths: datasets in `data/datasets/`, results in `data/results/`, training runs in `scratch/`.
- Keep the version limits in `pyproject.toml`. Cheaha's old OS cannot install newer packages.
- The branch `dino-reference` is an earlier version. Use it to check numbers and find bugs, not to copy code.
