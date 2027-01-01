# Project

**Can DINO learn to localize objects with limited data and compute?**

## Overview
This is a **re-implementation project with a research question**. We write two published methods ourselves, then
use them to test something their papers did not.

**Background.** To teach a computer to localize objects in photos, people usually draw a box around every object in
thousands of images. This is slow and expensive. DINO (Caron et al., 2021) [[1]](#references) trains a neural
network on images alone, with no boxes and no category names. The network sees different crops of the same photo
and learns to give them similar descriptions. The authors found something they had not trained for: inside the
network, the parts of the image that belong to an object stand out from the background. TokenCut (Wang et al.,
2022) [[2]](#references) groups the image regions that DINO describes in a similar way, and draws a box around the
main object. No human labels are used at any step.

**The gap.** These results come from large-scale training. The original DINO learned from ImageNet, about 1.3
million photos, and training the model size we use took 16 GPUs for about three days [[1]](#references). Later work
studied this kind of training with 50,000 to 300,000 images [[3]](#references). We go smaller, to fewer than
10,000, and ask whether the network still learns to separate objects from the background.

**What we do.** We write DINO ourselves and train it on one GPU, starting from a network that knows nothing. Our
training images are Imagenette [[4]](#references), a public subset of ImageNet with 10 easy categories such as
church, golf ball and garbage truck. We use its whole official training set, 9,469 images, and ignore the category
names. One training run takes about 2.3 hours, so we can repeat it several times to check that the result is not
luck.

We then test the network on a different dataset, Oxford-IIIT Pet [[5]](#references): photos of 37 cat and dog
breeds, where the task is to localize the animal. These breeds are **not** part of Imagenette. This is on purpose. We
want to know whether the network has learned what an object looks like in general, not whether it remembers the
categories it was trained on. To judge the result, we compare our network with one trained with category names, one
with no training, and the official DINO.

**Why it matters.** If our small DINO can localize the animals, then people without large datasets or many GPUs can
train a network on their own unlabeled photos and use it to locate objects, with no boxes to draw. If it cannot, we
learn something useful too: which abilities appear with little data and which ones need large-scale training.

## Method
We use two published methods: **DINO** to train a network, and **TokenCut** to draw boxes with it. First we test them as they
are at a small scale. DINO then fails to localize, so we find out why and test one change to its training, pasting small
crops on other photos. The results are in [report.md](report.md).

**Step 1. Train a network with DINO, on Imagenette.** We follow the training method of the DINO paper
[[1]](#references) and write the code ourselves. Only the scale is different:

| | DINO paper | Ours |
|---|---|---|
| Training photos | ImageNet, about 1.3 million | Imagenette, 9,469 |
| Compute | 16 GPUs, about 3 days | 1 GPU, about 2.3 hours |

Some settings, such as the batch size, must be smaller to fit one GPU. The method in the paper works like this: two
copies of the network, a student and a teacher, look at different crops of the same photo, and the student learns to
give the same output as the teacher. The teacher is a slow-moving average of the student.

**Step 2. Localize the animal in each Oxford-IIIT Pet photo.** The network from step 1 is now fixed. It divides the photo
into small square patches. We use it in two separate ways, each taken from one of the papers:

| | Comes from | How it works | Result |
|---|---|---|---|
| **Box** | TokenCut paper [[2]](#references) | Group the patches that the network describes in a similar way, and separate the object from the background | A box around the animal |
| **Mask** | DINO paper [[1]](#references) | Keep the patches that the network pays most attention to | The shape of the animal |

The box is our main result. The mask is a second check: it shows whether the network itself focuses on the animal,
without the help of TokenCut.

**Step 3. Score and compare.** The Oxford-IIIT Pet dataset includes the correct answer for each photo: which pixels belong to the
animal. The closer our box and mask are to this answer, the higher the score. We run steps 2 and 3 for four networks
(ours and three others, described below) and compare their scores.

## Experiments

### The four networks
All four have the same architecture, a small vision transformer (ViT-S/16). We train two of them ourselves.

| Network | Do we train it? | Training photos | Uses category names? | Why we include it |
|---|---|---|---|---|
| **Our DINO** | **Yes**, with DINO | Imagenette | No | The network we are testing |
| **Supervised** | **Yes**, as a normal classifier | Imagenette | Yes | Is DINO better than ordinary training with labels? |
| **Untrained** | No, its weights are random | None | No | How much does training help at all? |
| **Official DINO** | No, we download the authors' checkpoint | ImageNet | No | How good is DINO with large-scale training? |

Our DINO and the supervised network get the same photos and the same GPU time, so the comparison is fair. We train each
of them three times with different random seeds, to check that the result is not luck.

### What we measure
We ask questions 1 to 5 about all four networks. Question 6 is only about our DINO:

| Question | Photos | What we compare | Score |
|---|---|---|---|
| **1. Can it locate the animal?** (main question) | Oxford-IIIT Pet, official test split (3,662 photos; we leave out 7 whose correct mask is blank) | Our box and the correct box | **CorLoc:** % of photos where the box is right (IoU of at least 0.5) |
| **2. Is it better than a simple guess?** | Same | Our CorLoc and the CorLoc of a box around the whole photo | CorLoc |
| **3. Does it also work for cats?** Imagenette has a dog category but no cat category | Same, cats and dogs separately | Our box and the correct box | CorLoc for cats and for dogs |
| **4. Does it focus on the animal?** | Same | Our mask and the correct mask | **Mask IoU:** average IoU over all photos |
| **5. Does it describe photos of the same category in a similar way?** | Imagenette, 3,925 validation photos | Category of each photo and of its most similar training photos | **20-NN accuracy:** % of photos where they agree |
| **6. Do the small crops help DINO locate objects?** | Same as question 1 | Our DINO trained with and without small crops | CorLoc |

- **IoU** (intersection over union) measures how well two regions match: the area they share, divided by the total area
  they cover. 0 means no overlap and 1 means a perfect match.
- **20-NN** (20 nearest neighbors): DINO does not know any category names, so it cannot name a category itself. Instead,
  we find the 20 training photos whose descriptions are most similar to the new photo, look up their categories, and
  let them vote. The names are used only for this test, never to train DINO.
- **Small crops:** during training, DINO cuts each photo into 2 large crops and 6 small ones. A small crop may show only
  a door, while the teacher sees most of the church. This may be what teaches the network which parts belong to the same
  object. To test it, we train our DINO again with only the 2 large crops.

Question 5 helps us explain the others: a network may tell categories apart well and still fail to locate objects.

## References
1. M. Caron, H. Touvron, I. Misra, H. Jégou, J. Mairal, P. Bojanowski, A. Joulin. *Emerging Properties in
   Self-Supervised Vision Transformers.* ICCV 2021. <https://arxiv.org/abs/2104.14294>
2. Y. Wang, X. Shen, S. X. Hu, Y. Yuan, J. L. Crowley, D. Vaufreydaz. *Self-Supervised Transformers for Unsupervised
   Object Discovery Using Normalized Cut.* CVPR 2022. <https://arxiv.org/abs/2202.11539>
3. S. Konstantakos, J. Cani, I. Mademlis, D. I. Chalkiadaki, Y. M. Asano, E. Gavves, G. T. Papadopoulos.
   *Self-Supervised Visual Learning in the Low-Data Regime: A Comparative Evaluation.* Neurocomputing 620, 2025.
   <https://doi.org/10.1016/j.neucom.2024.129199>
4. J. Howard. *Imagenette: A Smaller Subset of 10 Easily Classified Classes from ImageNet.* 2019.
   <https://github.com/fastai/imagenette>
5. O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar. *Cats and Dogs.* CVPR 2012.
   <https://doi.org/10.1109/CVPR.2012.6248092>
