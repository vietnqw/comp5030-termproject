# Milestones on the way to 90%

Score: CorLoc of the method's own boxes, with IoU at least 0.5, the mean of seeds 0, 1 and 2. The entry names how the boxes
are read out: with TokenCut (`scripts/evaluate.py`) or with a classifier learned without labels
(`scripts/learn_objects.py`); our DINO and the official DINO get the same readout. We choose between methods on **all 3,673 Oxford-IIIT Pet practice photos**, where the official DINO gets 96.0% with TokenCut and a box around the whole
photo 54.2%. The ranges are 70-79%, 80-89% and 90-99%.

**A result is recorded only if all of these hold:**
1. **The range is set by the lower of two means of 3 seeds,** practice and test. A single good seed does not count.
2. **Legitimate training.** From scratch on the Imagenette training photos only: no labels, no official weights or masks,
   also not to steer a choice of our method. Networks from an earlier round are trained the same way.
3. **Practice labels only choose settings.** They choose between methods and thresholds, as a validation set does, and
   are never trained on. Every setting chosen with them is listed.
4. **Explained.** A control shows which part of the method gives the gain, with 3 seeds for the main control.
5. **Fair cost.** The total training of all rounds is reported, beside a baseline with at least as many epochs in total.
6. **Independent seeds.** In a method with several rounds, each seed runs every round itself.
7. **Audited.** A reviewer who did not write the code tries to find bugs, leaks and unfair comparisons. What they find is
   fixed or listed.
8. **Other scores.** TokenCut mask IoU, attention mask IoU, 20-NN, median box size, upside-down photos, cats and dogs, and
   VOC07 are reported. 20-NN may fall at most 5 points below our DINO's, and VOC07 may not fall.
9. **The test photos are scored once per method, after it is fixed,** and never used to choose between methods.
10. **Better than looking at nothing.** Practice CorLoc must be above the best fixed box, the same for every photo: 79.0%
    (from 17.5% to 82.5% of the width and 15% to 92.5% of the height, chosen with the practice labels). CorLoc at IoU 0.7
    and the mean IoU are reported beside it, because there a fixed box is much weaker.
11. **Right where the guess is wrong.** CorLoc on the "hard" practice photos, the 771 where that fixed box fails, is
    reported, and must be above that of P1 with TokenCut.

Rules 10 and 11 were added on 23 Dec, after we found that our boxes mostly mark the middle of the photo. We first used the
best *centred* box (77.5%; it fails on 826 photos). The second audit found the better one.

Each range keeps its best method. A better one replaces it, and the old one stays listed.

| Range | Method | Practice | Test | Training | Audit | Status |
|---|---|---|---|---|---|---|
| 70-79% | P1 (200 epochs) + linear classifier learned from its own TokenCut masks | 79.7 (81.4 / 79.7 / 78.0) | 79.1 (81.2 / 78.5 / 77.5) | about 2.5 h A100 + 6 min P100 per seed | accepted with caveats | **recorded, 24 Dec**; caveats below |
| 80-89% | P1 (400 epochs) + linear classifier learned from the masks of the same seed's 200-epoch P1 | 81.1 (82.2 / 80.5 / 80.6) | 81.2 (83.0 / 80.2 / 80.4) | 600 epochs per seed (200 + 400) | accepted with conditions | **passed the test, not recorded:** rule 5 is not met. The baseline with 600 epochs was started and stopped for lack of time |
| 90-99% | | | | | | not reached |

**Caveats of the 70-79% entry** (wording agreed with the reviewer):
- **It does not reliably beat a fixed box at IoU 0.5.** The same box for every photo gets 79.0% on the practice and 76.6% on
  the test photos. The difference is +0.7 (95% interval over photos -0.6 to 2.0) and +2.4 (1.1 to 3.8). With the three
  seeds as the unit, neither is significant (±4.2 and ±4.7). Seed 2 is below the box on practice and level with it on test.
- **At stricter overlap it clearly does:** at IoU 0.7, 53.4% against 37.4% on the test photos; mean IoU 67.0 against 59.6.
- **About half of the gain over TokenCut (5 of 10-11 points) comes from the 20% edge rule, which was chosen with Pet
  practice masks.** Without it the method gets 74.4% (practice) and 73.9% (test), below the fixed box.
- **Worse than fixed boxes** at IoU 0.3 (92.7 against 95.4), for cats (81.2 against 84.9) and for large animals (test photos).
- **Hard photos:** 47.6% on practice, against 40.1% for TokenCut on the same networks and 96.6% for the official DINO with
  the same classifier. Our DINO without pasting gets 44.2% with this classifier, so a gain from pasting is not shown there.
- The attention mask is worse than our DINO's (IoU 22.9 against 29.9, practice).
- The test photos had been scored before with P1 and TokenCut. This method was frozen before its single test scoring.

**Test photos, all networks, scored in the same pass** (means of 3 seeds, official DINO 1; CorLoc / hard / IoU 0.7; hard: the 856
test photos where the fixed box fails):

| | TokenCut | learned classifier |
|---|---|---|
| our DINO | 48.8 / 22.1 / 25.9 | 63.0 (70.0 / 54.8 / 64.2) / 44.8 / 38.0 |
| **P1** | 68.8 / 42.2 / 44.8 | **79.1** (81.2 / 78.5 / 77.5) / 50.5 / 53.4 |
| official DINO | 95.8 / 96.3 / 81.9 | 98.5 / 95.1 / 89.0 |

**P1 with TokenCut, below the first range:** P1 (paste on another photo, 200 epochs) gets 68.8% on the test photos (69.3 / 66.3 / 70.6)
and 68.9% on all practice photos (69.2 / 67.6 / 70.1). Its audit accepted it with conditions,
but neither we nor the audit compared it with a fixed box in the middle of the photo, which beats it (77.5% on the practice photos).

## Audit of P1 and P3, 23 Dec
The reviewer recomputed P1's gain from the raw scores of each photo and found no bug that inflates it: +16.5, +18.2 and
+25.1 points on the test photos for seeds 0, 1 and 2 (95% intervals over photos within 2 points of these). It holds at
IoU 0.3, 0.6 and 0.7, for cats and dogs, and on VOC07.

| Finding | What we did |
|---|---|
| Our first rules put P1 in the 70s by its practice score, but its test score is 68.8% | P1 is not recorded; the lower score now counts |
| The report said first-block attention separates all networks that localize; the official DINO breaks this | corrected |
| P1 trains about 7% longer than our DINO at 200 epochs | stated; our DINO with 240 epochs covers it on the practice photos |
| P1's attention mask is worse than an untrained network's | stated; the cause is still open |
| P3's edge rule (20%) was chosen with practice masks | listed as a tuned setting (rule 3); P3 without the rule to be run if P3 wins |
| P3 seeds could share one mask file | rule 6 |
| The controls of P1 have one seed | open |
| The practice set is heavily reused, and its first 1,000 photos cover 21 of 37 breeds | all 3,673 photos from now on |

## Audit of the learned classifier, 23 Dec
Method: P1 with 200 epochs, then one linear classifier on the last block's keys, learned from P1's own TokenCut masks
(`scripts/learn_objects.py`). **Accepted with conditions.** The reviewer recomputed the scores from the raw boxes and found no
bug and no label leak. The gain over TokenCut on the same networks is +10.8 points (+12.6 / +11.9 / +8.0). The numbers in this table
are those of the first version of the script; the current ones are in the status below.

| Finding | What we did |
|---|---|
| An off-centre fixed box gets 79.0%; the method's 79.8% is not clearly above it (+0.8, 95% interval -0.5 to 2.0) | rule 10 changed |
| At stricter IoU it is clearly above fixed boxes: 53.6% against 38.7% at IoU 0.7 | reported from now on |
| Against the method: worse than fixed boxes at IoU 0.3 (93.5 against 96.5), and than the centred box for cats (79.5 against 83.0) and large animals | stated here |
| The readout also helps our DINO, so not all of the gain is pasting | our DINO with three seeds: 62.8% against 79.7% |
| No control shows why it works | three controls added: largest group with TokenCut, position only, no edge rule |
| The masks it learns from still favour the middle (object in 68-73% of centre cells, 3-5% in the corners) | the position control tests it |
| The 20% edge rule was chosen with Pet practice masks and decides which photos it learns from | control without it: about half of the gain is due to it |
| VOC07, mask IoU, upside-down, cost missing | added to the script |

**Settings chosen with the practice labels:** P1 itself (from about 30 networks), the edge rule, keys instead of more
blocks, one round instead of 2 or 3, and trying a linear classifier at all. **Set once and not tuned:** cuts of 25-100% of the photo, 64
patches per photo, weight decay 0.001, threshold 0, the largest group.

### Status of the audit's conditions, 24 Dec
Method frozen: P1 with 200 epochs, then the classifier "learned" of `scripts/learn_objects.py`. Practice photos, seeds 0 / 1 / 2.

| | CorLoc | mean | hard | IoU 0.7, mean |
|---|---|---|---|---|
| **learned** | 81.4 / 79.7 / 78.0 | **79.7** | 43.1 / 45.3 / 54.5 | **52.9** |
| TokenCut | 69.2 / 67.6 / 70.1 | 68.9 | 36.6 / 37.6 / 46.0 | 45.9 |
| TokenCut, largest group | 70.9 / 69.2 / 71.9 | 70.6 | 37.6 / 38.3 / 47.1 | 46.6 |
| only the position | 64.1 / 66.3 / 35.5 | 55.3 | 11.5 / 10.0 / 17.0 | 6.7 |
| without the edge rule | 77.6 / 73.5 / 72.1 | 74.4 | 47.3 / 48.5 / 53.0 | 47.4 |

- **Against the best fixed box for each score** (difference, 95% interval over photos): CorLoc +0.7 (-0.6 to 1.9), IoU 0.7
  +14.2 (12.6 to 16.0), mean IoU +6.7 (6.1 to 7.3). So rule 10 is met only in the mean, not beyond doubt.
- **Against our DINO with the same classifier:** +16.9 (15.9 to 17.9), three seeds each.
- **Other scores:** mask IoU 67.9 / 65.8 / 62.7; upside down 80.5 / 79.0 / 79.5; VOC07 46.9 / 46.6 / 47.4 (TokenCut 40.0 /
  40.6 / 41.3). 20-NN is P1's own: 79.3 / 78.8 / 79.5, about 2 points below our DINO.
- **Cost:** 2.4-2.6 minutes on a P100 to learn the classifier, after TokenCut's masks of the training photos (about 3 minutes).
- **Total cost of one seed:** about 2.5 A100 hours for P1 and 6 P100 minutes. Our DINO with 240 epochs (about 2.8 A100 hours)
  costs more, but was scored only with TokenCut on the first 1,000 practice photos (53.5 / 49.9 / 50.9).
- **Median box:** 0.69 / 0.65 / 0.54 of the photo; the right boxes 0.53.
- **Second look of the reviewer, 24 Dec: record with caveats.** All numbers reproduce, and no new bug or leak. The classifier
  is fitted again in each run with the same seed and was not saved, so the files cannot prove that practice and test used exactly the
  same one. To be saved from now on.
