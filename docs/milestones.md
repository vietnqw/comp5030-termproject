# Milestones on the way to 90%

Score: TokenCut CorLoc with the last block's keys (`scripts/evaluate.py`), the mean of seeds 0, 1 and 2. We choose between
methods on **all 3,673 Oxford-IIIT Pet practice photos**, where the official DINO gets 96.0% and a box around the whole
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
| 70-79% | | | | | | not reached |
| 80-89% | | | | | | not reached |
| 90-99% | | | | | | not reached |

**Just below the first range:** P1 (paste on another photo, 200 epochs) gets 68.8% on the test photos (69.3 / 66.3 / 70.6)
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
bug and no label leak. The gain over TokenCut on the same networks is +10.8 points (+12.6 / +11.9 / +8.0).

| Finding | What we did |
|---|---|
| An off-centre fixed box gets 79.0%; the method's 79.8% is not clearly above it (+0.8, 95% interval -0.5 to 2.0) | rule 10 changed |
| At stricter IoU it is clearly above fixed boxes: 53.6% against 38.7% at IoU 0.7 | reported from now on |
| Against the method: worse than fixed boxes at IoU 0.3 (93.5 against 96.5), and than the centred box for cats (79.5 against 83.0) and large animals | stated here |
| The readout also helps our DINO, so not all of the gain is pasting | seeds 1 and 2 of our DINO running |
| No control shows why it works | three controls added: largest group with TokenCut, position only, no edge rule |
| The masks it learns from still favour the middle (object in 68-73% of centre cells, 3-5% in the corners) | the position control tests it |
| The 20% edge rule was chosen with Pet practice masks and decides which photos it learns from | listed; control without it |
| VOC07, mask IoU, upside-down, cost missing | added to the script |

**Settings chosen with the practice labels:** P1 itself (from about 30 networks), the edge rule, keys instead of more
blocks, one round instead of 2 or 3, and trying a linear classifier at all. **Set once and not tuned:** cuts of 25-100% of the photo, 64
patches per photo, weight decay 0.001, threshold 0, the largest group.
