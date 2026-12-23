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
10. **Better than looking at nothing.** Practice CorLoc must be above the best fixed box in the middle of every photo:
    77.5% (65% x 80% of the photo, chosen with the practice labels). So 70-77.5% counts for nothing.
11. **Right where the guess is wrong.** CorLoc on the 826 practice photos where that fixed box fails is reported (official
    DINO 96.7%, P1 seed 0 38.9%), and must be above P1's.

Rules 10 and 11 were added on 23 Dec, after we found that our boxes mostly mark the middle of the photo.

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
