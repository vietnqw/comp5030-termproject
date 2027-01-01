# Plan

The idea, the method steps and the questions are in [project.md](project.md). This file says who does what, and when.

## 1. Task division
The project has three steps. Each person owns one.

| | Step 1: Train DINO | Step 2: Localize the object | Step 3: Compare the networks |
|---|---|---|---|
| **Who** | **Phat** | **Tuan** | **Viet** |
| **Goal** | Get a DINO network trained on a small dataset | Use a network to localize the object in a photo, and check if the answer is right | Find out if our DINO is better than the other networks |
| **Write code for** | DINO training | TokenCut (box), attention (mask), and the scores for both | Supervised training, the category test (20-NN), and shared code that everyone uses to read the photos and open the four networks |
| **Train** | Our DINO, with and without small crops | Nothing | The supervised network |
| **Test** | Short test run: DINO learns and does not collapse | TokenCut matches the paper; then box and mask scores for every network, and for the whole-photo box | Category test (20-NN) for every network: do photos of the same category get similar descriptions? |
| **Explain** | Do the small crops help? When does DINO start to localize objects? | Where does it work, and where does it fail? Cats or dogs? | Which network is best, and is the comparison fair? |
| **Result** | Trained DINO networks | Box and mask scores, example photos | Final table with all scores |
| **Also coordinates** | Poster | Progress report and final report | Slides, Cheaha jobs, code .zip |

Nobody has to wait: Tuan starts with the official DINO, which is already trained, and Viet trains the supervised network
while Phat trains ours.

**Everyone** writes and presents their own step in the report, slides and poster, and must be able to explain it in Q&A.
**Coordinating** means collecting everyone's parts, keeping one style and submitting on time. It does not mean doing all
the work.

## 2. Implementation plan
**Final goal:** a fair, tested answer to "Can DINO learn to locate objects with limited data and compute?", explained in
the report, talk and poster.

| Phase | Dates | What we have at the end |
|---|---|---|
| 1. Re-implement DINO and TokenCut, and check the code | 17 to 20 Dec | Code we can trust, and the progress report |
| 2. Train and score | 20 to 23 Dec | Scores for all networks |
| 3. Explain the results | 24 to 27 Dec | Final tables and figures |
| 4. Write and present | 28 Dec to 9 Jan | Talk, poster, report |

### Phase 1: Re-implement DINO and TokenCut, and check the code
Until phase 2 we use only the 3,673 Oxford-IIIT Pet photos outside the test split, called **practice photos** here.

| # | Task | Who | Files | Done when | Status |
|---|---|---|---|---|---|
| 1 | Shared code to read the photos | Viet | `src/data.py`, `src/models.py`, `tests/test_data.py`, `tests/test_models.py` | All three datasets open with the right number of photos | done |
| 2 | **Re-implement TokenCut**, and write the box score | Tuan | `src/tokencut.py`: `tokencut`, `patches_to_box`; `scripts/evaluate.py`: `find_object`, `box_iou`, `score_objects`; `tests/test_tokencut.py`, `tests/test_evaluate.py` | Official DINO scores within about 1 point of the paper's 68.8% on VOC07 | done |
| 3 | Attention mask and its score; whole-photo box | Tuan | `src/tokencut.py`: `attention_mask`, `patches_to_pixels`; `scripts/evaluate.py`: `mask_iou`, whole-photo box in `score_objects` | Both are scored on the practice photos | done |
| 4 | **Re-implement DINO training** | Phat | `src/dino.py`, `scripts/train_dino.py`, `scripts/check_dino.py`, `tests/test_dino.py` | With the same inputs, our code gives the same loss, head output and schedules as the authors' public code. A 20-epoch test run (about 16 minutes) does not collapse, and we know the time per epoch | done |
| 5 | Supervised training, and the category test (20-NN) | Viet | `scripts/train_supervised.py`; `scripts/evaluate.py`: `vote`, `score_categories`; `src/data.py`: `CENTER_CROP` | A short test run learns, and the test works on the official DINO | done |
| 6 | **Progress report** | Tuan collects | - | Submitted with the results we have by then | to do |

Task 2 is a check on our own code: the [TokenCut paper](https://arxiv.org/abs/2202.11539) reports 68.8% with the same
network and photos (VOC07, [Everingham et al., 2010](https://doi.org/10.1007/s11263-009-0275-4)).

### Phase 2: Train and score
| # | Task | Who | Files | Runs | GPU-hours | Answers | Status |
|---|---|---|---|---|---|---|---|
| 7 | Train our DINO, 200 epochs | Phat | runs `scripts/train_dino.py`; saves to `scratch/` | 3 | about 8 | Main question | done |
| 8 | Train the supervised network for the same GPU time | Viet | runs `scripts/train_supervised.py`; saves to `scratch/` | 3 | about 8 | Main question | done |
| 9 | Train our DINO without small crops, 200 epochs | Phat | runs `scripts/train_dino.py --small-crops 0` | 3 | about 5 | Question 6 | done |
| 10 | Score every network on the test photos, once | Tuan (box, mask), Viet (20-NN) | runs `scripts/evaluate.py`; saves to `data/results/` | all networks | under 1 | Questions 1 to 6 | done |

- Each training is repeated three times with different random seeds, so we can tell a real difference from luck.
- The untrained network is also scored with three seeds. The official DINO needs only one score.
- Our DINO is saved every 20 epochs, so Phat can study when it starts to localize objects.
- The training needs about 20 GPU-hours in total. DINO takes about 2.3 hours per run, measured in the 20-epoch test run.

### Improve our DINO (branch `improve`)
Our DINO separates the Imagenette categories but does not localize the animals. We find out why and test a fix, with
the same rules: decisions on the practice photos, the test photos scored once, 3 seeds. Owners are decided later.

| # | Task | Files | Status |
|---|---|---|---|
| 14 | Find out why our DINO does not localize: layer by layer, during training, at another photo size | `scripts/diagnose.py` | done |
| 15 | Add iBOT's masked patch loss, which trains every patch and not only the class token | `src/dino.py`, `scripts/train_dino.py --patch-loss` | done: it fails |
| 16 | Train it with 3 seeds, with a control for its extra training time, and score once on the test photos | runs `scripts/train_dino.py`, `scripts/evaluate.py` | trained; test scoring on hold |
| 17 | Test offline why our DINO does not localize: nuisance patterns, object signal, what the class token rests on | `scripts/test_hypotheses.py` | done |
| 18 | Screen two fixes that make the background useless for matching crops (P1 paste, P2 background swap), 100 epochs, seed 0 | `src/dino.py`, `scripts/train_dino.py --paste / --swap-from` | done: P1 passes on CorLoc |
| 19 | Confirm P1: 3 seeds, 200 epochs, against our 200-epoch DINO | runs `scripts/train_dino.py --paste` | done: improves and localizes; masks worse |
| 20 | Ablations of P1: paste on grey, paste with hard edges (seed 0, 100 epochs) | `scripts/train_dino.py --paste grey / hard` | done: the other photo is what helps |
| 21 | Ablation of P1 with a mixed target, as in Un-Mix (seed 0, 100 epochs, P100) | `scripts/train_dino.py --paste mixed` | done: P1 needs the one-photo target |
| 22 | Compare P1 with earlier work; figures and a draft report section | `scripts/figures.py`, `docs/report-improvement.md` | draft done; to be reviewed |
| 23 | Better boxes than P1. P3: paste only the object that P1 found, with variants (seed 0, 100 epochs, P100); learned classifier; P1 with 400 epochs; goal at least 90% CorLoc | `scripts/find_objects.py`, `scripts/train_dino.py --objects` | stopped: 79.1% recorded, 81.2% not recorded (no equal-cost baseline), 90% not reached |

Fixed before any test photo is scored:
- **Control:** our DINO trained for the same GPU time as the fix, 3 seeds. The 200-epoch runs give the same-epoch
  comparison.
- **Main score:** test CorLoc. Also mask IoU, and on the practice photos the attention on the animal.
- **"Improves"** only if all 3 seeds of the fix beat all 3 seeds of the control (with 3 against 3, chance alone does
  this 1 time in 20). **"Localizes"** only if all 3 also beat the whole-photo box (53.4%). We report each seed's
  number, not only the mean.

### Phase 3: Explain the results
No more training. Tables and figures are final on **Sun 27 Dec**.

| # | Task | Who | Files | Status |
|---|---|---|---|---|
| 11 | Final table: is our DINO better than the other networks, and is the difference larger than the spread between runs? | Viet | `scripts/figures.py`: final table | to do |
| 12 | Where it works and fails: cats and dogs, small and large animals, example photos | Tuan | `scripts/figures.py`: failure analysis and example photos | to do |
| 13 | What helps DINO: small crops, and scores during training | Phat | `scripts/figures.py`: small-crop comparison and training curves | to do |

### Phase 4: Write and present
| Task | Who | Files | By |
|---|---|---|---|
| Report draft with all results | Everyone writes their step, Tuan collects | - | Thu 31 Dec |
| Slides and poster ready | Viet (slides), Phat (poster) | - | Sat 2 Jan |
| Two timed rehearsals | Everyone | - | Sun 3 and Mon 4 Jan |
| **Presentation and poster** | Everyone | - | **Tue 5 Jan** |
| **Final report and code .zip** | Tuan (report), Viet (code) | - | **Sat 9 Jan, 11:59 PM** |
 
The talk is 15 minutes plus 5 of Q&A, split to match the grading:

| Graded part | Weight | Who | Minutes |
|---|---|---|---|
| Problem formulation | 20% | Viet | 3 |
| Methodology | 25% | Phat (DINO), Tuan (TokenCut) | 3 + 2 |
| Data and experimental setup | 15% | Viet | 1 |
| Results and analysis | 20% | Viet (comparison), Tuan (where it fails), Phat (small crops) | 2 + 2 + 1 |
| Conclusion, with each member's contributions (required) | - | Everyone | 1 |
| Slide quality and communication | 20% | Everyone | - |
