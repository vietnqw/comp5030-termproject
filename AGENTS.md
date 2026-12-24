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
- Make small commits with short messages that name the task and its owner from `docs/plan.md`, such as
  `Task 2 (owner: Tuan): add TokenCut`.

## Files
`src/` holds code that is imported, `scripts/` holds code that is run. Add each file when it is needed. "Encoder" in the
code is what the docs call a network.

| File | Purpose |
|---|---|
| `src/models.py` | ViT-S/16, `load_encoder`, `encode` |
| `src/data.py` | Imagenette, Oxford-IIIT Pet, VOC07 |
| `src/dino.py` | crops, head, loss, teacher update, schedules |
| `src/tokencut.py` | TokenCut boxes, attention masks |
| `scripts/train_dino.py` | DINO training |
| `scripts/check_dino.py` | compares our DINO code with the authors' public code |
| `scripts/train_supervised.py` | supervised training |
| `scripts/evaluate.py` | box score (CorLoc), mask IoU and 20-NN for one encoder |
| `scripts/test_position.py` | do our boxes follow the animal, or the middle of the photo? |
| `scripts/probe_boxes.py` | diagnostic with the correct masks: are the features good enough to find the animal? |
| `scripts/learn_objects.py` | finds objects with a linear classifier learned from our own TokenCut masks |
| `scripts/combine_readouts.py` | check: does reading at several photo sizes, or several seeds together, give better boxes? |
| `scripts/refine_boxes.py` | check: does snapping the masks to colour edges give better boxes? |
| `scripts/probe_context.py` | diagnostic with the correct masks: do the features hold more than a linear classifier can read? |
| `scripts/train_objects.py` | trains the network further on the object masks it found itself |
| `scripts/find_objects.py` | object masks for the training photos, from a trained network |
| `scripts/figures.py` | tables and plots for the report |
| `tests/` | fast tests of `src/` and `scripts/` |
| `jobs/` | Cheaha job files |

## Method rules
- Follow the DINO and TokenCut papers. Where a setting must differ, say so in a comment with the paper's value, so that
  the report can list it.
- Keep the comparison fair: all training and scoring code reads photos through `src/data.py`, and gets its network
  from `src/models.py`.
- Save an encoder with `torch.save(vit.state_dict(), path)`. For DINO, save the teacher.

## Scoring rules
- Debug on the Oxford-IIIT Pet trainval split. Never make a decision based on its test split.
- Score the last checkpoint. Never pick one by its score.
- The correct box is the box around the animal pixels of the mask, because the boxes supplied with Oxford-IIIT Pet
  cover only the head. Leave out the border pixels: many masks have a false border line along the edge of the photo.
  A predicted box is right if its IoU is at least 0.5.
- Our mask: average the attention heads and keep the patches that hold 60% of the attention. Ignore the uncertain border
  pixels when scoring.
- Record the seed, GPU model, epochs and training time of every run.
- Report only numbers this code produced, including bad ones.

## Running
- Cheaha: `git pull`, then `sbatch jobs/gpu.sbatch -m scripts.<name> [args]` from the project root. Never
  compute on the login node.
- Tests: `sbatch jobs/gpu.sbatch -m pytest` on Cheaha, or `uv run pytest` on a laptop. The laptop command installs
  PyTorch, so ask before the first time.
- Use relative paths: datasets in `data/datasets/`, results in `data/results/`, training runs in `scratch/`.
- Keep the version limits in `pyproject.toml`. Cheaha's old OS cannot install newer packages.
