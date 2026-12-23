# Milestones on the way to 90%

Score: CorLoc on the first 1,000 Oxford-IIIT Pet practice photos (`scripts/diagnose.py`, last block). The official DINO gets
97.0%, a box around the whole photo about 53%. The ranges are 70-79%, 80-89% and 90-99%.

**A result is recorded only if all of these hold:**
1. **Three seeds.** The mean of seeds 0, 1 and 2 is in the range. A single good seed does not count.
2. **Legitimate.** Trained from scratch on the Imagenette training photos only: no labels, no official weights or masks.
   The practice photos are used to choose between methods, never to train.
3. **Explained.** A control shows which part of the method gives the gain.
4. **Audited.** A reviewer who did not write the code tries to find bugs, leaks and unfair comparisons, and what they
   find is fixed or listed.
5. **Other scores are reasonable.** We also report TokenCut mask IoU, attention mask IoU, 20-NN accuracy, box size, upside-down
   photos, cats and dogs, and VOC07. A large loss in any of them must be explained.
6. **Checked on unseen photos.** The Pet test photos are scored once per recorded method, after it is fixed. This
   score is shown beside the practice score, and is the one we report.

Each range keeps its best method. A better one replaces it, and the old one stays listed below.

| Range | Method | Practice, 3 seeds | Test, 3 seeds | Training | Audit | Status |
|---|---|---|---|---|---|---|
| 70-79% | P1, paste on another photo | 71.7 / 69.7 / 73.3 (mean 71.6) | 69.3 / 66.3 / 70.6 (mean 68.8) | 200 epochs | in progress | candidate |
| 80-89% | | | | | | |
| 90-99% | | | | | | |
