# Instructions for coding agents

COMP5030 term project. Question: can DINO, trained from scratch on 9,469 unlabeled Imagenette images
with about 2.5 hours on one GPU, learn to localize objects? We compare four frozen ViT-S/16 encoders:
ours, supervised on the same images with the same GPU time, untrained, and official DINO.

Read `docs/project.md` for the idea and `docs/plan.md` for tasks, experiments and dates. Update an experiment's
status in `docs/plan.md` when it changes.

## Style
- Write the simplest clear code that works. Every team member must be able to explain it.
- Build only what the current experiment needs: no extra options, classes, wrappers or config files.
- Keep one place for each piece of logic. Delete unused code.
- Comment only what the code cannot show. Cite the paper for non-obvious choices.
- Test logic that could be silently wrong. Tests run on a laptop CPU without downloads.
- Make small commits with short messages.

## Files (flat; add each one when it is needed)
| File | Purpose |
|---|---|
| `models.py` | ViT-S/16, `load_encoder`, `encode` |
| `data.py` | Imagenette, Oxford-IIIT Pet, VOC07 |
| `train_supervised.py` | supervised baseline |
| `evaluate.py` | 20-NN, CorLoc and mask IoU for one encoder |
| `tokencut.py` | TokenCut boxes, attention masks |
| `figures.py` | tables and plots for the report |
| `dino.py` | crops, head, loss, teacher update, schedules |
| `train_dino.py` | DINO training |

- Evaluation reads every encoder through `load_encoder` and `encode`. Do not add a second way.
- Training scripts save the encoder with `torch.save(vit.state_dict(), path)`. For DINO, save the teacher.

## Evaluation rules
- VOC07 comes first: official DINO + our TokenCut must reach about 68.8% CorLoc. Until it does, no other
  localization number counts.
- Debug on the Oxford-IIIT Pet trainval split. Score its test split only with the final protocol, and never tune on it.
- Always evaluate the last checkpoint. Never pick one by its score.
- A box is correct at IoU >= 0.5. Oxford-IIIT Pet boxes come from the mask, because the
  supplied boxes cover only the head.
- Mask IoU: average the attention heads, keep 60% of the attention mass, ignore border pixels.
- Include the whole-photo box as a baseline.
- Use seeds 0, 1 and 2 for the main comparison. Record GPU model, epochs and training time for every run.
- Report only numbers produced by this code. Never invent or round away a bad result.

## Running
- Laptop: `uv sync`, then `uv run pytest`.
- Cheaha: `git pull`, then `sbatch jobs/gpu.sbatch <script>.py [args]` from the project root. Never compute on
  the login node. Viet submits all jobs.
- Use relative paths only: datasets in `data/datasets/`, results in `data/results/`, runs in `scratch/`.
- Cheaha's old OS has no wheels for recent packages. Keep the version limits in `pyproject.toml`.
- The branch `dino-reference` is an earlier version. Use it to cross-check numbers, not to copy code.
