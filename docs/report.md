# Can DINO learn to localize objects from 9,469 photos on one GPU?

Draft of the final report. Every number comes from our own code: `python -m scripts.figures` prints the table and draws the figures.

## Summary
DINO learns from photos without any labels, and the official network, trained on 1.3 million photos, is known to separate objects
from their background. We ask whether this still happens with 9,469 photos and one GPU. **It does not.** Our DINO learns to
tell categories apart, but boxes drawn from it find the animal in only 48.8% of the test photos. A box around the whole
photo does better (53.4%). We found a likely reason: **our DINO describes a photo mostly by its background.** We then changed one thing.
Half of the small training crops are pasted on another photo, so that the background no longer helps. This raises the score to **68.8%**, and
it is better for every one of three random seeds. The result is still far below the official DINO (95.8%), and below a
fixed box in the middle of every photo (76.6%).

## 1. Problem
Drawing boxes around objects by hand is slow and expensive. DINO [1] and TokenCut [2] together find objects without any boxes or category
names, but DINO was trained on 1.3 million photos with 16 GPUs for about three days. We ask two questions:
1. Does DINO still learn to localize objects from fewer than 10,000 photos on one GPU?
2. If not, why, and can a small change help?

## 2. Method
**Network.** A small vision transformer (ViT-S/16). It cuts a photo into patches of 16 x 16 pixels. One extra token, the class
token, describes the whole photo.

**DINO.** Two copies of the network, a student and a teacher, see different crops of one photo. The student learns to give the same output as
the teacher. The teacher is a slow-moving average of the student and sees only the 2 large crops; the student also sees 6 small ones. We wrote this
ourselves and checked it against the authors' code.

**TokenCut.** It turns the network's patch features into a box. Patches with similar features are connected, and the photo is split into the
two groups with the weakest connection between them. The group with the most extreme patch is the object. Nothing is trained here. With the
official DINO our code gets 68.6% on VOC07; the TokenCut paper has 68.8%.

**Our change: pasting.** Half of the student's small crops are shrunk to 40-75% of their side and pasted at a random place on a small crop of another photo. **The
target does not change:** it is still the teacher's output for the first photo alone. To match it, the student must find out
which part of the crop belongs to the first photo.

![Small crops before and after pasting](figures/method.png)

*Figure 1. Top: small crops. Bottom: the same crops, each pasted on the one to its left (the first on the last).*

## 3. Data and setup
| | Photos | Used for |
|---|---|---|
| Imagenette [3], training | 9,469 | training, without category names |
| Imagenette, validation | 3,925 | 20-NN: can the network tell categories apart? |
| Oxford-IIIT Pet [4], trainval ("practice") | 3,673 | all decisions |
| Oxford-IIIT Pet, test | 3,662 | final scores |
| VOC07, trainval | 5,011 | check of TokenCut, and a second set of photos |

- **Main score: CorLoc.** The share of photos where our box overlaps the correct one with an IoU of at least 0.5. We also report 0.7.
- **Comparisons:** an untrained network, a network trained with category names for about the same GPU time, our DINO without small crops, and the official
  DINO.
- **Simple guesses:** a box around the whole photo, and the best box that is the same for every photo. We chose the second with the correct boxes of
  the practice photos, so it is the hardest simple guess to beat.
- **Training:** 200 epochs, 64 photos per step, one A100 GPU, about 2.3 hours (2.5 with pasting). Everything is trained with 3 random seeds.
- Settings that differ from the DINO paper: batch size 64 instead of 1,024, with the learning rate scaled by the paper's rule, and 6 small
  crops instead of 10.

## 4. Results
Test photos, mean of 3 seeds, with each seed in brackets.

| | CorLoc | CorLoc at IoU 0.7 | VOC07 CorLoc | 20-NN |
|---|---|---|---|---|
| Untrained | 43.4 (43.3 / 43.5 / 43.5) | 22.7 | 24.6 | 31.9 |
| Supervised | 46.4 (47.2 / 44.5 / 47.4) | 23.8 | 28.4 | 87.4 |
| DINO without small crops | 49.0 (49.2 / 47.9 / 49.8) | 24.6 | 29.2 | 69.0 |
| Our DINO | 48.8 (52.8 / 48.1 / 45.5) | 25.9 | 30.3 | 81.4 |
| **Our DINO + paste** | **68.8** (69.3 / 66.3 / 70.6) | **44.8** | **40.6** | 79.2 |
| Official DINO | 95.8 | 81.9 | 68.6 | 99.1 |
| *Box around the whole photo* | 53.4 | - | 30.8 | - |
| *Best fixed box* | 76.6 | 37.4 | - | - |

The best fixed box is chosen separately for each of the two IoU limits.

![CorLoc of every network](figures/corloc.png)

*Figure 2. Each dot is one seed; the number is the mean.*

**Plain DINO does not localize.** All three seeds are below the whole-photo box. Yet it tells categories apart (20-NN 81.4%, untrained 31.9%), so
it did learn something. The small crops help with categories, but not with boxes.

**Why: it looks at the background.** We described each practice photo three times: whole, the animal alone and the background alone. Then we
asked which of the two parts is more similar to the whole.

| Similarity to the animal minus similarity to the background | |
|---|---|
| Untrained (one seed) | -0.29 |
| Our DINO | -0.26 (-0.26 / -0.26 / -0.27) |
| **Our DINO + paste** | **-0.01** (-0.03 / +0.01 / -0.02) |
| Official DINO | +0.61 |

This suggests a shortcut. Crops of one photo share their background, and with few photos that is enough to match them.

**Pasting helps.** CorLoc rises by 20 points on the test photos and by 10 on VOC07. Every seed with pasting beats every seed without it. It
costs 2 points of 20-NN and 7% more training time.

**What makes it work.** Two controls change one part each (practice photos, 100 epochs, one seed).

![Controls](figures/controls.png)

*Figure 3. Pasting helps only with another photo behind the crop and a target that describes one photo.*

- **Pasting on plain grey does nothing** (49.0 against 48.4). Shrinking and moving a crop is not what helps.
- **A mixed target removes the gain** (47.2 against 69.4). The crops are pasted in the same way, but the target is a mix of both photos, so the student no longer
  has to tell them apart.

**Where it works.** The gain is not from larger boxes.

![CorLoc by size](figures/corloc_by_size.png)

*Figure 4. The test photos in 5 equal groups, from the smallest to the largest animal.*

![Examples](figures/examples.png)

*Figure 5. Eight test photos picked at random.*

## 5. Limits
- **A fixed box beats us at IoU 0.5** (76.6 against 68.8), because most pets are large and near the middle. At the stricter IoU of 0.7 we are
  better (44.8 against 37.4). On the 856 test photos where the fixed box fails, pasting finds 42.2% and plain DINO 22.1%, the official DINO 96.3%.
- **The attention mask gets worse** (IoU 23.6 against 30.2, untrained 28.2). Pasting helps the patch features that TokenCut reads, not the class
  token's attention. We do not know why.
- **The controls have one seed.** Their gap of 20 points is much larger than the spread between seeds (about 7 points).
- **We tried other ideas that did not help or were not kept,** among them a loss on hidden patches (iBOT) and swapping backgrounds. Pasting was chosen on the
  practice photos, so its practice score may be slightly too good. The test photos were not used to choose it.
- We trained on Imagenette only and do not know if pasting helps with more data.

## 6. Related work
Pasting for self-supervised learning is not new. DiLo [5] and Ryali et al. [6] paste the object, cut out with a separate saliency method. CP2 [7] pastes a
random region, but tells the network where it is. Un-Mix [8] and SDMP [9] mix two photos and also mix the target. We paste a random crop, keep the
target of one photo, and give no hint about where it is. We did not find this exact combination in the papers we read, but we do not claim to be first.
**Our contribution is the test on little data, the diagnosis, and the two controls that show what pasting needs.**

## 7. Conclusion
With 9,469 photos, plain DINO learns categories but not objects, because the background is enough to solve its task. Making the background useless
brings much of the ability back. What is still missing compared with the official DINO probably needs more photos; that is the next thing to test.

**Contributions of each member:** to be written by the team.

## References
1. Caron et al. *Emerging Properties in Self-Supervised Vision Transformers.* ICCV 2021. [2104.14294](https://arxiv.org/abs/2104.14294)
2. Wang et al. *Self-Supervised Transformers for Unsupervised Object Discovery Using Normalized Cut.* CVPR 2022. [2202.11539](https://arxiv.org/abs/2202.11539)
3. Howard. *Imagenette.* 2019. <https://github.com/fastai/imagenette>
4. Parkhi et al. *Cats and Dogs.* CVPR 2012. <https://doi.org/10.1109/CVPR.2012.6248092>
5. Zhao et al. *Distilling Localization for Self-Supervised Representation Learning.* [2004.06638](https://arxiv.org/abs/2004.06638)
6. Ryali et al. *Characterizing and Improving the Robustness of Self-Supervised Learning through Background Augmentations.* [2103.12719](https://arxiv.org/abs/2103.12719)
7. Wang et al. *CP2: Copy-Paste Contrastive Pretraining for Semantic Segmentation.* [2203.11709](https://arxiv.org/abs/2203.11709)
8. Shen et al. *Un-Mix: Rethinking Image Mixtures for Unsupervised Visual Representation Learning.* [2003.05438](https://arxiv.org/abs/2003.05438)
9. Ren et al. *A Simple Data Mixing Prior for Improving Self-Supervised Learning.* [2206.07692](https://arxiv.org/abs/2206.07692)
