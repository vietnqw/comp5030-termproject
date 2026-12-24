# Making small-data DINO localize (draft report section)

**Summary.** Trained on 9,469 photos, our DINO does not localize objects: its boxes are no better than a box around the
whole photo. We found that it describes a photo by its background. One change to the student's input, pasting some of
its small crops on another photo while keeping the target, raises CorLoc on the Oxford-IIIT Pet test photos from 48.8%
to 68.8% (mean of 3 seeds) and on VOC07 from 30.3% to 40.6%. Two controls show what the change needs: the other photo,
and a target that describes only one of the two photos.

**Important limit, found on 23 Dec:** a fixed box in the middle of every photo gets 77.5% on the Pet practice photos, more
than P1 (68.9%). P1's boxes follow the size and place of the animal only weakly (section 7).

## 1. What goes wrong
We compared our DINO with the official one on 1,000 practice photos (Pet, trainval split).

- **The information is there, but it is not the strongest pattern.** A linear classifier on the patch keys tells animal
  from background patches with an AUC of 0.93-0.94 (official DINO: 0.99). But the difference between animal and
  background is only 0.5 times as strong as the strongest other pattern in the keys (official: 1.3 times), and TokenCut
  splits the photo by the strongest pattern.
- **The class token follows the background.** We compared the class token of a photo with that of the animal alone and
  of the background alone. The official DINO's is closer to the animal (cosine difference +0.62), ours to the background
  (-0.27 to -0.28), like an untrained network's (-0.31).

This suggests a shortcut. DINO asks for the same output for different crops of a photo. Crops of one photo share its
background, so with few photos the background is enough to match them.

That self-supervised networks rely on backgrounds is known: DiLo [1] shows it for contrastive methods trained on ImageNet.

## 2. The change
Half of the student's small crops of a photo A are shrunk to 40-75% of their side and pasted, with soft edges, at a
random place on a small crop of another photo B. The target stays the teacher's output for A. The teacher, the loss and
all other settings are unchanged, and training takes about 7% longer at 200
epochs (149-151 minutes against 138-141). Our DINO trained for 240 epochs, which costs more time than this, does not
localize either (section 7).

On average B covers about two thirds of a pasted crop, and nothing tells the network where A is.

## 3. Results
We fixed the rule before scoring the test photos: the change "improves" DINO only if each of its 3 seeds beats each
of the 3 seeds without it, and it "localizes" only if all 3 beat the whole-photo box. Both hold.

| 200 epochs, seeds 0 / 1 / 2 | Our DINO | Our DINO + paste | Official DINO |
|---|---|---|---|
| CorLoc, Pet test (whole-photo box: 53.4) | 52.8 / 48.1 / 45.5 | **69.3 / 66.3 / 70.6** | 95.8 |
| CorLoc, VOC07 (whole-photo box: 30.8) | 31.1 / 31.5 / 28.4 | **40.0 / 40.6 / 41.3** | 68.6 |
| Attention mask IoU, Pet test (untrained: 29.7 / 29.2 / 25.5) | **38.3 / 26.7 / 25.5** | 24.1 / 23.4 / 23.4 | 55.9 |
| TokenCut mask IoU, Pet practice photos | 35.9 / 30.6 / 29.4 | **51.6 / 51.2 / 55.9** | 88.7 |
| 20-NN accuracy, Imagenette | **80.9 / 81.5 / 81.7** | 79.3 / 78.8 / 79.5 | 99.1 |

![CorLoc of every network](figures/corloc.png)

*Figure 1. Each dot is one seed; the number is the mean. The dashed line is a box around the whole photo.*

- It closes 42% of the gap to the official DINO on the Pet test photos, and 27% on VOC07.
- **The gain is not from larger boxes.** It is largest where a large box cannot be right: +23 and +30 points on the two
  groups with the smallest animals (figure 2). Small objects are also where the official DINO is still far ahead.
- **It has a cost.** 20-NN accuracy falls by about 2 points, and the attention mask gets worse, below that of an
  untrained network (section 5).

![CorLoc by object size](figures/corloc_by_size.png)

*Figure 2. The photos in 5 equal groups, from the smallest to the largest object. Means of 3 seeds (official DINO: 1).*

## 4. Why it works
Each control changes one part of the method (100 epochs, seed 0, practice photos).

![Ablations](figures/ablations.png)

*Figure 3. Orange: pasting on another photo with the one-photo target. Blue: no pasting. Grey: controls.*

- **The other photo is needed.** Pasting on plain grey gives 50.0%, the same as no pasting (49.2%). Shrinking and moving
  the crop does not help by itself.
- **The one-photo target is needed.** The mixed control pastes in the same way, but its target is the average of the
  teacher's outputs for A and B, weighted by their area. The gain disappears (48.2% against 71.1%).
- **The soft edges are not needed** (70.5% without them). They are also not a clean blend: a rim of about 4 pixels around the
  pasted piece is up to 40% greyer than the photo below it.

Our explanation: to give A's output for a crop that also shows B, the network must tell which patches belong together.
TokenCut reads exactly this. On grey, everything visible is A; with a mixed target, B counts too. In both cases the
network can use the whole crop, so there is nothing to separate. The controls fit this explanation, but we did not
measure the separation directly.

## 5. The attention gets worse
The last block's class token looks at the animal less after pasting (1.06-1.09 times as much as elsewhere, against
1.15-1.45), so the attention mask is worse. This also happens in the two controls that do not improve CorLoc, so it is
a side effect of pasting, not a part of what helps. The patches themselves separate the object better: TokenCut's own
object patches, used as a mask, reach 51-56% against 29-36%.

In the first block it is the other way around: the runs with paste and a one-photo target attend to the animal
1.43-1.61 times as much, our DINO and the two controls that fail 0.95-1.09. This is not a general sign of localizing:
the official DINO has 0.99, and networks that do not localize reach 1.36 (DINO without small crops). A possible reason is that two pasted photos can be told apart by color and texture, which the first
blocks see. We did not test this.

## 6. Related work, and what is new
Pasting for self-supervised learning is not new, and neither is keeping the target of one photo:

| Method | What is pasted | Target | Is the network told where it is? |
|---|---|---|---|
| DiLo [1], Ryali et al. [2] | the object, cut out with a saliency method | one photo | no, but the saliency mask picks the object |
| InsLoc [3] | a random crop | one photo | yes, its features are read inside the box |
| CP2 [4] | a random region | one photo | yes, its features are read inside the mask |
| RegionCL [5] | a random region | one photo per region | yes, by the mask |
| HEXA [6], Un-Mix [7] | a random region (Un-Mix also blends) | mixed | no |
| SDMP [8], in DINO | half of the small crops are mixed | mixed | no |
| **Ours**, in DINO | a random crop | one photo | **no** |

- **What we did not find in earlier work:** a random crop, the target of one photo, and no hint about where or what the
  object is. We read these papers' methods and searched the web, but not exhaustively, so we do not claim to be first.
- **SDMP is the closest method:** it also changes half of DINO's small crops, but mixes the target, and reports +0.4
  points of linear accuracy on ImageNet. Our mixed control resembles it (it leaves out SDMP's second loss between mixed
  images) and does not localize better than plain DINO on our data.
- **A difference from DiLo:** there, grey backgrounds work about as well as photos. This is not a contradiction. DiLo
  cuts out the object, so grey already removes its background. We paste a random crop with its own background, so only
  the second photo gives the network something to ignore.

**Our contribution** is the test at small scale, the diagnosis, and the two controls that show which parts of the
change matter for localization.

## 7. Limits
- **P1 does not beat a fixed box in the middle of the photo.** On all practice photos the best such box (65% x 80% of the
  photo, chosen with the practice labels) gets 77.5%, and one with 75% of each side 75.4%. P1, seed 0 with 100 epochs, gets
  69.4%, and 38.9% on the 826 photos where the best fixed box fails (official DINO: 96.7%). The sizes of its boxes and the right ones have
  a correlation of 0.24 (official: 0.81). Our rule for "localizes" (section 3) used only the whole-photo box, which is
  too weak a baseline for these photos.
- One sign of the change fades with training. After 100 epochs the class token is closer to the animal than to the
  background (+0.16), after 200 it is close to neither (-0.04 to 0.00; our DINO: -0.27 to -0.28).
- We compared about 30 networks on the same 1,000 practice photos, which cover only 21 of the 37 breeds. P1's CorLoc is
  71.6% on these, but 68.9% on all 3,673 practice photos and 68.8% on the test photos.
- The controls use one seed. Their gap (21 points or more) is much larger than the spread of the seeds at 200 epochs (6
  points for our DINO), but we did not repeat them.
- In a first screen (seed 0, 100 epochs) the change passed our CorLoc check by a wide margin but failed two of the
  rules we had set, on attention and on the attention mask. We continued because CorLoc is our main score.
- Everything was trained on Imagenette with ViT-S/16. We do not know if the change helps with more data.
- The mixed control ran on a P100 and the other runs on an A100. The same run on both gave the same loss to 3
  decimals over 5 epochs.
- **What we tried without success:** iBOT's masked patch loss (CorLoc 35.5-43.2% on the practice photos; the patches of
  a photo became nearly the same), 20% more epochs (49.9-53.5%), and swapping the background outside the teacher's own
  attention mask (43.8% after 100 epochs).

## References
1. Zhao et al. *Distilling Localization for Self-Supervised Representation Learning.* [2004.06638](https://arxiv.org/abs/2004.06638)
2. Ryali et al. *Characterizing and Improving the Robustness of Self-Supervised Learning through Background Augmentations.* [2103.12719](https://arxiv.org/abs/2103.12719)
3. Yang et al. *Instance Localization for Self-supervised Detection Pretraining.* [2102.08318](https://arxiv.org/abs/2102.08318)
4. Wang et al. *CP2: Copy-Paste Contrastive Pretraining for Semantic Segmentation.* [2203.11709](https://arxiv.org/abs/2203.11709)
5. Xu et al. *RegionCL: Exploring Contrastive Region Pairs for Self-supervised Representation Learning.* [2111.12309](https://arxiv.org/abs/2111.12309)
6. Li et al. *Self-supervised Pre-training with Hard Examples Improves Visual Representations.* [2012.13493](https://arxiv.org/abs/2012.13493)
7. Shen et al. *Un-Mix: Rethinking Image Mixtures for Unsupervised Visual Representation Learning.* [2003.05438](https://arxiv.org/abs/2003.05438)
8. Ren et al. *A Simple Data Mixing Prior for Improving Self-Supervised Learning.* [2206.07692](https://arxiv.org/abs/2206.07692)
