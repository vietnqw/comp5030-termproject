# Log

What we did in each task of [plan.md](plan.md), how we checked it, what went wrong and what we decided.

## Phase 1: Write the code and check it
Two changes from our proposal, decided in this phase:
- **One extra DINO experiment instead of three.** We keep only DINO without the small crops (task 4), to see whether
  they help it find objects. The proposal also had DINO without centering (a correction of the teacher's output that
  stops the outputs from all becoming the same) and DINO without the teacher. The DINO paper already shows that both
  fail, so we don't repeat them.
- **Each network is trained three times**, with different random seeds, using the GPU time saved. Then we can tell a
  real difference between networks from luck.

### Task 1: Shared code to read the photos and open the networks (Viet)
- **Did:** code that reads the photos of three datasets (`src/data.py`) and opens four networks (`src/models.py`).
  All training and scoring code uses these two files, so every network is trained and scored on exactly the same
  photos. Tests: `tests/test_data.py`, `tests/test_models.py`.
  - The three datasets:
    - **Imagenette:** photos of 10 easy categories taken from ImageNet, such as dogs, churches and parachutes. We train
      our networks on its training photos.
    - **Oxford-IIIT Pet:** photos of 37 cat and dog breeds, one animal per photo. Each photo has a mask that marks
      every pixel as animal, background or the uncertain edge between them. We use it to score how well a network
      localizes the animal.
    - **VOC07 (PASCAL VOC 2007):** everyday photos with boxes drawn around 20 kinds of objects. We use it only to
      check that our TokenCut (task 2) gives the same score as its paper.
  - The four networks. All are the same small vision transformer (ViT-S/16), which cuts a photo into patches of 16×16
    pixels and describes each patch with a list of numbers:
    - **official DINO:** trained by the DINO authors on 1.3 million ImageNet photos. The best we can hope for.
    - **untrained:** random weights. The worst case.
    - **our DINO:** trained by us with DINO on Imagenette, without using the category labels.
    - **supervised:** trained by us on Imagenette using the category labels.
- **Checked:** every photo opens, and each dataset has the expected number of photos:
  - Imagenette: 9,469 training photos and 3,925 validation photos.
  - Oxford-IIIT Pet: 3,673 practice photos (1,185 cats, 2,488 dogs) and 3,662 test photos. We try out and debug
    everything on the practice photos, and score on the test photos only once, at the end.
  - VOC07: 5,011 photos.
- **Problems:**
  - **Our correct boxes for Oxford-IIIT Pet were too big.** To score a box that a network predicts, we compare it with
    a correct box around the animal. The boxes that come with Oxford-IIIT Pet cover only the animal's head, so we make
    our own correct box from the mask: the smallest box that holds every pixel the mask marks as animal or edge.
    To test the scoring, we scored the simplest possible guess, a box around the whole photo. It was right for 79.9%
    of the practice photos, far too good for a guess. Looking at the masks showed why: many have a false edge line
    along the border of the photo, so our correct box covered almost the whole photo. Now the correct box holds only
    the animal pixels (`OxfordPet` in `src/data.py`), and the whole-photo box is right for 54.2% of the practice photos.
  - **14 Oxford-IIIT Pet masks are blank** (7 practice photos, 7 test photos), so these photos have no correct box. We
    leave them out (`BLANK_MASKS` in `src/data.py`), which is why the counts above are 7 lower than the dataset's own counts.
- **Decisions:** we shrink large Oxford-IIIT Pet photos before scoring, so that their longer side is at most 480
  pixels (in `OxfordPet`, `src/data.py`). The mask is shrunk with the photo.
  - Why: TokenCut (task 2) measures how similar every patch is to every other patch, so its time and memory grow with
    the square of the number of patches. A 480×360 photo has 660 patches, or about 0.4 million pairs. But Oxford-IIIT
    Pet photos come in many sizes: 6,254 of its 7,390 photos are larger than 480 pixels, and the largest is 3,264×2,448
    pixels. That is about 31,000 patches, or about 1 billion pairs, which is too slow and needs too much GPU memory.
  - Why 480: VOC07 photos are at most 500 pixels, and we score them at full size, as the TokenCut paper does. With 480,
    Oxford-IIIT Pet photos are about the same size as the photos on which we checked our TokenCut.

### Task 2: Draw a box around the object with TokenCut (Tuan)
- **Did:** TokenCut finds the object without any training. Its steps (`tokencut` in `src/tokencut.py`):
  1. The network's last layer gives each patch a list of 384 numbers (its "key"). Two patches with similar keys
     probably show the same thing.
  2. It links every pair of patches whose keys are more than 0.2 similar (on a scale from -1 to 1).
  3. It cuts these links into two groups of patches so that few links cross between the groups (a "normalized cut").
     One group is the object and the other the background.
  4. The object is the group that holds the patch that stands out most. Of that group, it keeps only the patches
     connected to that patch.

  Then `patches_to_box` draws the box around these patches. `scripts/evaluate.py` runs this on every photo
  (`find_object`) and scores the boxes (`box_iou`, `score_objects`). Tests: `tests/test_tokencut.py`,
  `tests/test_evaluate.py`.
- **How it is scored: CorLoc,** the % of photos where the predicted box is right. A box is right if it overlaps the
  correct box well: the area they share is at least half of the area they cover together (IoU ≥ 0.5). On VOC07 the
  correct boxes come with the dataset, and a photo counts as right if the predicted box matches any of its objects. On
  Oxford-IIIT Pet we make the correct box from the mask (task 1).
- **Checked:** we repeated the TokenCut paper's own experiment: the official DINO network on the 5,011 VOC07 photos. We
  get **68.6%**, and the paper reports 68.8%. The plan accepted up to about 1 point of difference, so our TokenCut
  works like the authors'.
- **Decisions:** all settings are the paper's: the keys of the last layer, the 0.2 limit for a link, and a very weak
  link (0.00001) instead of none between other patches, so that the cut always works.

### Task 3: Find the object with the attention mask (Tuan)
- **Did:** a second way to find the object, which gives its shape instead of a box. Besides the patches, the network
  has one extra token that sums up the whole photo (the "class token"). In the last layer, it decides how much to take
  from each patch: its "attention". The layer does this 6 times in parallel ("heads"). We average the 6 heads and keep
  the patches with the most attention that together hold 60% of it (`attention_mask` in `src/tokencut.py`). Each kept
  patch becomes 16×16 pixels of the mask (`patches_to_pixels`). `scripts/evaluate.py` scores the mask (`mask_iou`).
  It also scores a box around the whole photo as a simple guess (in `score_objects`). Tests:
  `tests/test_tokencut.py`, `tests/test_evaluate.py`.
- **How it is scored: mask IoU,** how much our mask and the Oxford-IIIT Pet mask overlap: the area they share divided
  by the area they cover together, from 0% (no overlap) to 100% (the same). Pixels on the uncertain edge of the animal
  are not counted.
- **Checked:** with tasks 2 and 3 done, we scored both ways of finding the animal on the 3,673 Oxford-IIIT Pet
  practice photos. Only the two networks that we don't train ourselves are scored so far:

  | | TokenCut box: CorLoc | cats | dogs | Attention mask: mask IoU |
  |---|---|---|---|---|
  | official DINO | 96.0% | 93.4% | 97.2% | 55.7% |
  | untrained | 42.1% | 43.0% | 41.6% | 29.9% |
  | box around the whole photo | 54.2% | - | - | - |

  - The official DINO is far ahead of the untrained network on both scores, so both really measure how well a network
    finds the animal.
  - The box around the whole photo beats the untrained network, because in many photos the animal fills most of the
    photo. Our DINO must beat 54.2% CorLoc to show that it learned to find objects.
  - The mask IoU has no outside reference yet: no paper reports it on Oxford-IIIT Pet, and we have not scored a mask
    of the whole photo. For now we can only compare networks with each other.
- **Decisions:**
  - 60% comes from the DINO paper, which shows its masks this way.
  - The DINO paper shows the mask of its best head. We average the heads instead, because picking the best head needs
    the correct masks, which a method that finds objects on its own does not have.

### Task 4: DINO training (Phat)
- **Did:** our own code for DINO training. Its parts are in `src/dino.py`:
  - **Crops:** each Imagenette photo is cut into 2 large crops (224×224 pixels, covering 40% to 100% of the photo) and
    6 small crops (96×96 pixels, covering 5% to 40%). Each crop gets random changes in color, blur and flipping.
  - **Student and teacher:** two copies of the network. Each one, through a "head" of a few extra layers, turns a crop
    into 65,536 scores, which give the chance that the crop belongs to each of 65,536 groups that DINO invents.
  - **Loss:** the student must give, for every crop, the same chances that the teacher gives for the large crops of
    the same photo. So it must recognise a whole dog from a small crop of its ear.
  - **Teacher update:** the teacher is not trained directly. After each step it moves slightly toward the student.
  - **Schedules:** how the learning rate and some other settings change during training.

  `scripts/train_dino.py` runs the training, and `scripts/check_dino.py` compares parts of our code with the
  authors'. Tests: `tests/test_dino.py`.
- **Checked:**
  - **The head, loss and schedules match the DINO authors' public code.** We gave the same random numbers to our code
    and to theirs, and got the same head outputs, loss and center (from epoch 0 to 199), learning rate, weight decay
    and teacher momentum, up to rounding error. The crops and the full training step are not compared.
  - **Our DINO learns something after a 20-epoch test run** (an epoch is one pass over the 9,469 Imagenette training
    photos; the run took 14 minutes). On the 20-NN category test (task 5) it gets 37.2%, against 31.5% for the
    untrained network.
  - **It does not yet localize better than the untrained network:** on the Oxford-IIIT Pet practice photos it gets
    CorLoc 43.3% (untrained: 42.1%) and mask IoU 27.9% (untrained: 29.9%). This may be because 20 epochs is early; the
    full runs in phase 2 are 200 epochs.
- **Problems:**
  - **Is it collapsing? Not in the 20-epoch test run; we keep watching in phase 2.** The DINO paper names two ways DINO
    can "collapse" and learn nothing: the teacher puts every photo in the same one group, or spreads every photo evenly
    over all groups. It watches two numbers:
    - **KL:** how much the student still differs from the teacher. It falls to 0 in both kinds of collapse.
    - **Entropy:** how evenly the teacher spreads a photo over the groups. It falls to 0 in the first kind and rises to
      its maximum, 11.09 for 65,536 groups, in the second.

    In our run the KL fell from 0.78 to 0.28, and the entropy stayed between 9.88 and 10.45. A falling KL could be the
    start of a collapse, but three things say it is not:
    - The KL is still far from 0.
    - The network learned: on the category test it gets 37.2%, against 31.5% for the untrained network.
    - The KL stayed at about 0.34 from epoch 5 to 13, and fell only in the last 7 epochs. Because the run was planned
      for 20 epochs, its learning rate falls to almost 0 over epochs 11 to 20, so the student changes less and less and
      the teacher catches up with it. A 200-epoch run keeps a high learning rate for much longer.

    Only a 200-epoch run can confirm this, and that is task 7 in phase 2. There we watch the KL, and stop the run if it
    gets close to 0.
- **Decisions:** we have one GPU instead of the paper's 16, so some settings differ from the DINO paper:
  - 64 photos per training step (paper: 1,024). The paper spreads its 1,024 photos over 16 GPUs, 64 per GPU, so our
    one GPU handles what each of its GPUs did. More would fit in our GPU's memory, but Imagenette is small: a batch of
    64 gives 147 training steps per epoch, while a batch of 1,024 would give only 9. A smaller batch costs little: in
    the paper's test (Table 9, 100 epochs on ImageNet, no small crops) the 20-NN score is 57.9% with a batch of 128 and
    59.9% with 1,024. The learning rate is scaled with the batch, by the paper's rule (0.0005 × 64 / 256).
  - 6 small crops per photo (paper: 10 in its best network, 6 in its ablation studies). Fewer crops make each step
    faster.
  - 200 epochs, which take about 2.3 hours. With three seeds, DINO with and without small crops, and the supervised
    network, phase 2 needs about 20 GPU-hours.

### Task 5: Supervised training, and the category test (Viet)
- **Did:**
  - **The supervised network** (`scripts/train_supervised.py`): the same network with one extra layer that turns its
    description of the photo into 10 scores, one per Imagenette category. It learns from the labels to give the right
    category the highest score. Its settings are the usual ones for training this kind of network with labels (from
    the DeiT paper), with simpler random changes to the photos. Only the network is saved, without the extra layer, so
    it is scored exactly like the others.
  - **The category test** (`vote` and `score_categories` in `scripts/evaluate.py`), which shows whether a network has
    learned what is in a photo without any extra training. Every photo is prepared the same way for all networks:
    resized and cut to 224×224 pixels around the center (`CENTER_CROP` in `src/data.py`). Tests:
    `tests/test_evaluate.py`.
- **How it is scored: 20-NN.** The network describes every Imagenette photo with a list of 384 numbers. Each of the
  3,925 validation photos looks for the 20 training photos with the most similar description, and takes the category
  that they vote for; more similar photos get a stronger vote. The score is the % of validation photos that get their
  true category. Guessing gives 10%, because there are 10 categories. The method and its settings are the DINO paper's.
- **Checked:**
  - **The test works:** the official DINO gets 99.1%. The untrained network gets 31.5%, well above guessing,
    probably because colors and textures alone already differ between categories (blue sky behind parachutes, for
    example).
  - **The supervised network learns:** after a 20-epoch test run (1.7 minutes) its extra layer names the category of
    73.2% of the validation photos, and it gets 72.2% on 20-NN. The two are close, so its description of a photo holds
    what it learned. Our DINO after 20 epochs gets 37.2%.
- **Decisions:** to be fair, the supervised network gets the same GPU time as our DINO, not the same number of epochs.
  We measured both in the 20-epoch test runs. The first epoch is slower, because it starts up the photo loading, so
  we use the epochs after it:
  - DINO: 0.78 minutes for the first epoch, then 0.69 minutes per epoch. 200 epochs take 0.78 + 199 × 0.69 ≈ 139
    minutes, or 2.3 hours.
  - Supervised: 0.15 minutes for the first epoch, then 0.081 minutes per epoch, about 8.5 times faster. DINO runs 8
    crops of each photo through the student and 2 through the teacher, while supervised runs one photo through one
    network.
  - In 139 minutes the supervised network trains 1 + (139 − 0.15) / 0.081 ≈ 1,700 epochs.

  Supervised training also scores the validation photos every 20 epochs, which adds a little time but no training.

### Task 6: Progress report (Tuan)
The progress report, with the results above.

## Phase 2: Train and score
Every training run below used one NVIDIA A100 80GB GPU on Cheaha. Each kind of network is trained three times, with
random seeds 0, 1 and 2. The seed sets the random starting weights and the random choices during training (photo
order, crops), so the three runs differ only by luck.

### Task 7: Train our DINO, 200 epochs (Phat)
- **Did:** three runs of `scripts/train_dino.py` (seeds 0, 1, 2), with the settings of task 4: 200 epochs, 64 photos
  per step, 2 large and 6 small crops per photo. Each run saves the teacher network every 20 epochs
  (`scratch/dino_s0/epoch_020.pth` and so on, for task 13), the last one as `final.pth` (scored in task 10), and writes
  its loss, KL and entropy for every epoch in `log.jsonl`.
- **Checked:**
  - **Time:** 139.5, 138.1 and 140.8 minutes, as planned in task 5 (139 minutes).
  - **No collapse.** This answers the open question of task 4. In all three runs the KL is lowest at epoch 6 (0.31 to
    0.33), then rises: about 0.41 at epoch 20, 0.47 at epoch 50, 0.62 at epoch 100 and 0.65 at epoch 200. The entropy
    falls from 10.2 at epoch 1 to 8.0 or 8.1 at epoch 200, far from both collapse values (0 and 11.09): the teacher
    puts each photo into fewer of its groups, but not every photo into the same one. In the 20-epoch test run of task 4
    the KL fell to 0.28 at epoch 20; here, with the learning rate still high at epoch 20, it is 0.41 and rising. So
    that fall came from the learning rate going to 0, as we thought.

### Task 8: Train the supervised network for the same GPU time (Viet)
- **Did:** three runs of `scripts/train_supervised.py --epochs 1700` (seeds 0, 1, 2), with the settings of task 5 and
  128 photos per step. 1,700 epochs is the number that task 5 computed to take the same time as 200 epochs of our DINO.
- **Checked:**
  - **Time:** 147.0, 146.3 and 147.9 minutes, 7 to 8 minutes (about 5%) more than our DINO. An epoch took 0.086
    minutes instead of the 0.081 measured in the 20-epoch test run. The difference is small, so we keep the runs.
  - **It learns its task well:** its extra layer names the category of 87.3%, 87.1% and 87.2% of the 3,925 Imagenette
    validation photos at the end. Most of this comes early: about 68% at epoch 20, 82% at epoch 200 and 86% at epoch
    1,000. It stays between 87.0% and 87.4% over the last 60 epochs, so it does not get worse from training this long.

### Task 9: Train our DINO without small crops, 200 epochs (Phat)
- **Did:** three runs of `scripts/train_dino.py --small-crops 0` (seeds 0, 1, 2): each photo gives only the 2 large
  crops. Everything else is as in task 7, including the number of epochs, so the two differ only by the small crops.
- **Checked:**
  - **Time:** 71.9, 70.3 and 71.7 minutes, half of our DINO with small crops: the 6 small crops cost as much time as the
    2 large ones. The 3 runs took 3.6 GPU-hours, under the 5 planned.
  - **No collapse:** the KL is lowest at epoch 33 to 35 (0.34 to 0.35) and ends at 0.52 or 0.53. The entropy falls
    from 10.2 to 7.6.

### Task 10: Score every network on the test photos, once (Tuan: box and mask, Viet: 20-NN)
- **Did:** `scripts/evaluate.py` scored 13 networks: the official DINO, the untrained network with seeds 0, 1 and 2
  (three different sets of random weights), and the last saved network (`final.pth`) of each of the 9 runs of tasks 7
  to 9. Box and mask on the 3,662 Oxford-IIIT Pet test photos, 20-NN on the 3,925 Imagenette validation photos. The
  scores of each network are in `data/results/test/<network>.json` and `data/results/imagenette/<network>.json`, with
  the result for every photo.
- **Results:** the mean over the 3 seeds, ± the spread (standard deviation) between them. For the official DINO there
  is one network, so no spread.

  | | TokenCut box: CorLoc | cats | dogs | Attention mask: mask IoU | 20-NN |
  |---|---|---|---|---|---|
  | official DINO | 95.8% | 93.7% | 96.9% | 55.9% | 99.1% |
  | our DINO | 48.8 ± 3.7% | 53.1 ± 1.2% | 46.8 ± 4.9% | 30.2 ± 7.1% | 81.4 ± 0.4% |
  | our DINO without small crops | 49.0 ± 1.0% | 53.2 ± 2.6% | 47.0 ± 0.3% | 26.9 ± 3.6% | 68.9 ± 0.6% |
  | supervised | 46.4 ± 1.6% | 48.7 ± 0.8% | 45.3 ± 2.7% | 30.2 ± 2.6% | 87.4 ± 0.1% |
  | untrained | 43.4 ± 0.2% | 47.1 ± 0.8% | 41.7 ± 0.2% | 28.2 ± 2.3% | 31.9 ± 0.4% |
  | box around the whole photo | 53.4% | - | - | - | - |

- **Checked:**
  - The official DINO and the box around the whole photo score about the same on the test photos as on the practice
    photos (task 3): CorLoc 95.8% against 96.0%, and 53.4% against 54.2%. The untrained network with seed 0 gets 20-NN
    31.5%, as in task 5.
- **What the numbers show** (the final comparison, with the spread, is task 11):
  - **Our DINO learned to tell the Imagenette categories apart:** 20-NN 81.4%, against 31.9% untrained. The supervised
    network, which learns from the labels, gets 87.4%.
  - **But its boxes are not better than a box around the whole photo:** CorLoc 48.8%, below 53.4% in all three runs
    (52.8%, 48.1% and 45.5%). It is above the untrained network (43.4%), and so is the supervised network (46.4%).
  - **Its masks are no better than the untrained network's:** mask IoU 30.2%, against 28.2% untrained, and the spread
    between its runs is large: 38.3%, 26.7% and 25.5%.
  - **The small crops help the 20-NN score but not the box:** 81.4% against 68.9% on 20-NN, and 48.8% against 49.0% on
    CorLoc.
  - To confirm in phase 3: why our DINO's boxes and masks are poor although it tells categories apart (Tuan, task 12),
    and whether its saved networks localize better at some epoch (Phat, task 13).

## Improve our DINO
Phase 2 showed that our DINO tells the Imagenette categories apart but does not localize the animals. Here we look for
the cause and test a fix.

### Task 14: Find out why our DINO does not localize
- **Did:** `scripts/diagnose.py` scores one network on the first 1,000 Oxford-IIIT Pet practice photos, at each of
  its 12 blocks (layers) instead of only the last. For each block it gives the TokenCut CorLoc with that block's
  keys, the attention-mask IoU with that block's attention, and a new number, the **attention on the animal**: the
  share of the class token's attention (heads averaged) that falls on animal pixels, divided by the share of the
  photo that the animal covers. 1 means the attention ignores where the animal is; 2 means it is twice as dense on the
  animal as elsewhere. For the last block it also measures whether one patch takes most of the attention, as the
  artifact tokens of Darcet et al. (2024) do. We scored the official DINO, the untrained network, our DINO (seeds 0,
  1, 2, and seed 0 at epochs 20, 60, 100 and 140), our DINO without small crops and the supervised network (seed 0).
  Scoring is not timed, so these runs used P100 GPUs, which were free.
- **Checked:**
  - **The official DINO localizes in its deeper blocks only:** CorLoc 43% at block 1, 66% at block 4, 82% at block 8
    and 97% at block 12; the attention on the animal grows from 1.0 to 2.9.
  - **No block of our DINO localizes:** its best block gets 56.5%, 55.9% and 54.8% (seeds 0, 1, 2), about the
    whole-photo box. Its attention on the animal in the last block is 1.45, 1.24 and 1.15, and never above 1.45 in
    any block. The supervised network is similar (1.2 to 1.6), and the untrained network gets 1.00. So using another
    block would not help: the network itself does not separate the animal from the background.
  - **More training helps slowly:** for seed 0 at epochs 20, 60, 100, 140 and 200, the last block's attention on the
    animal is 1.05, 1.32, 1.39, 1.44 and 1.45, its mask IoU 27%, 31%, 34%, 37% and 39%, and its CorLoc 40%, 46%,
    52%, 53% and 54%. It still rises at the end, but slowly, and the learning rate there is near 0.
  - **The photo size is not the cause:** with photos shrunk to 224 pixels (the training size) instead of 480, our DINO
    and the official DINO score about the same as before (last block CorLoc 52.8% and 96.0%).
  - **No artifact tokens:** the patch with the most attention holds 0.9% to 2.5% of it in our networks.
  - **But our patches do know where the animal is.** A linear classifier (logistic regression) on the last block's
    patch keys, fit on the first 500 photos and scored on the other 500, tells animal patches from background patches
    with an AUC of 0.93, 0.94 and 0.94 (our DINO, seeds 0, 1, 2; 1 is perfect, 0.5 is a guess). The official DINO gets
    0.99, the supervised network 0.94 and the untrained network 0.70. So the information is there; what fails is
    reading it out without labels. TokenCut and the attention follow the strongest pattern of similarity between
    patches. In the official DINO this pattern is animal against background. In ours, other patterns are stronger,
    so TokenCut's boxes are too large: their median area is 1.3 times the correct box's, against 1.12 for the official
    DINO.
  - **What TokenCut's split follows instead.** TokenCut splits the patches by the values of one vector (the second
    eigenvector of its graph). For each photo we measure how strongly this vector follows four patterns: how much of
    each patch is animal, the patch's brightness, and its left-right and top-bottom position (absolute correlation, 0
    = not at all, 1 = exactly), and average over the 1,000 photos:

    | | animal | brightness | left-right | top-bottom |
    |---|---|---|---|---|
    | official DINO | 0.84 | 0.40 | 0.15 | 0.14 |
    | our DINO, seeds 0, 1, 2 | 0.50, 0.47, 0.48 | 0.50, 0.49, 0.44 | 0.17 | 0.41, 0.45, 0.44 |
    | supervised (seed 0) | 0.49 | 0.42 | 0.18 | 0.33 |
    | our DINO without small crops (seed 0) | 0.41 | 0.62 | 0.16 | 0.28 |
    | untrained (seed 0) | 0.40 | 0.87 | 0.18 | 0.26 |

    The untrained network splits by brightness, the official DINO by the animal. Ours follows the animal and the
    brightness about equally, and the top-bottom position three times as much as the official DINO: it often splits
    the upper part of the photo from the lower part. Imagenette photos are often laid out this way (a church under
    the sky, a truck on a road). The animal cannot explain this, because the official DINO, which follows the
    animal, follows the top-bottom position only at 0.14. These patterns are related (a dark animal on a light
    background), so the table describes the failure; it does not prove its cause.
  - **But position does not take a larger part of our keys.** With every photo squeezed to 224 × 224, we average the
    last block's keys over the 1,000 photos at each of the 196 positions: this is the part of a key that every photo
    shares at that position. It holds 11.7%, 11.9% and 12.7% of the keys' variance in our DINO (seeds 0, 1, 2) and
    14.3% in the official DINO, so a position code does not drown out the object. Its shape differs: in the official
    DINO, rows (top-bottom) and columns (left-right) hold about equal parts (7.3% and 5.6%), while in ours rows hold
    9.2% to 9.8% and columns only 2.1% to 2.6%. Our network encodes the height in the photo, as the split above
    suggests. Without small crops this shared part almost disappears (2.3%), and the supervised network has 5.4%.
  - **TokenCut's link limit of 0.2 suits our networks:** it links 39% to 45% of patch pairs in our DINO, and 44% in the
    official DINO, so the graph is neither empty nor full.
  - **The small crops help the patches:** without them, the classifier's AUC is 0.88 instead of 0.94, although CorLoc
    showed no difference (task 9).
- **What this does not show:** why. The official DINO is trained with the same loss, which acts only through the
  class token, and its patches localize well, so that loss is not the cause by itself: the difference is the data
  and the training length. Our epoch curve still rises at epoch 200, so undertraining is not ruled out.
- **Decisions:** we try a loss that trains every patch directly (task 15). It should make patches of the same object
  more similar to each other, which is what TokenCut reads, and not only add information. We try it because with 9,469 photos the class token
  alone may be satisfied by background and texture (even the untrained network gets 31.9% on 20-NN). El-Nouby et al.
  (2021, arXiv 2112.10740) found that pre-training by restoring hidden parts of a photo is "more robust to the type
  and size of the pre-training data" than methods that compare whole-photo descriptions, as DINO does. They did not
  test iBOT, which combines both, so this is a reason to try it, not evidence that it works here. Because the loss also costs time,
  it is compared with our DINO trained for the same GPU time (task 16). We do not try a fix aimed at position: the
  share of the keys that position explains is not larger in our DINO than in the official one.

### Task 15: iBOT's masked patch loss
- **Did:** `--patch-loss` adds iBOT's loss (Zhou et al., 2022): the student, with 10-50% of the patches of half of its
  large crops hidden, must give the teacher's output for each hidden patch. Our one change from iBOT's public code is
  a separate head for the patches (iBOT shares one), so that the only change from our DINO is the added loss. 3 seeds,
  200 epochs, A100.
- **Checked:** it fails. CorLoc 39.7%, 35.5%, 43.2% (seeds 0, 1, 2; our DINO: 54.3%, 48.3%, 48.2%), mask IoU 26-28%,
  attention on the animal about 1.2, the classifier's AUC 0.69-0.77 (our DINO 0.93-0.94). The patches collapse to one
  code per photo: the average cosine between two patch keys of the same photo is 0.66-0.71, against 0.04-0.10
  for patches of two photos (our DINO: about 0.16 and 0.07; official DINO 0.17 and 0.11), already 0.63 at epoch 20. The class
  token's teacher entropy stays near 10.1, against 7.6 for our DINO.
- **Decisions:** we drop the patch loss. Repairing it (a shared head, block masks) would test iBOT again, not our
  failure.

### Task 16: Control for more training
- **Did:** our DINO for 240 epochs, seeds 0, 1, 2. On the A100 the patch loss costs only 3.5% more time per epoch
  (0.727 against 0.702 minutes), so the 200-epoch runs already are the same-time control; the 240-epoch runs ask
  whether more epochs help.
- **Checked:** CorLoc 53.5%, 49.9%, 50.9% against 54.3%, 48.3%, 48.2% at 200 epochs. 20% more epochs gives at most
  2.7 points, within the spread of the seeds.

### Task 17: Test offline why our DINO does not localize
- **Did:** `scripts/test_hypotheses.py`, on the same 1,000 practice photos, with no training. For each network: CorLoc
  after removing from the keys the part that brightness, height or (as a control) left-right position explains; the
  **object margin**, how much the keys vary between animal and background divided by the strongest pattern within
  them (TokenCut needs it above about 1); and whether the class token of the whole photo is closer to that of the
  animal alone or of the background alone (the rest filled with grey; above 0 means the animal).
- **Checked:**

  | | CorLoc | without height | without left-right | without brightness | object margin | class token: animal minus background |
  |---|---|---|---|---|---|---|
  | official DINO | 97.0 | 92.3 | 93.7 | 71.0 | 1.30 | +0.62 (99% of photos above 0) |
  | our DINO, seeds 0, 1, 2 | 54.3, 48.3, 48.2 | 59.2, 52.7, 51.1 | 52.8, 46.4, 46.5 | 47.6, 39.8, 41.7 | 0.50 | -0.27 (about 20%) |
  | supervised (seed 0) | 47.4 | 52.6 | 47.4 | 41.7 | 0.50 | +0.08 (55%) |
  | untrained (seed 0) | 42.5 | 43.2 | 41.0 | 35.8 | 0.23 | -0.31 (22%) |

  Also: CorLoc on upside-down photos changes by less than 2.2 points; cats are found as well as dogs, although
  Imagenette has no cats; keeping only the key directions the class token reads changes CorLoc by less than 2.
- **What this shows:** our class token rests on the background, no more on the animal than an untrained network's
  does; the official DINO's rests on the animal. And the animal signal in our keys is weak (margin 0.5), rather than a
  nuisance being strong: removing height gains about 4 points (6 against the left-right control), and brightness
  carries part of the animal, so removing it hurts every network. The grey fill is a photo no network was trained on,
  so the class token numbers are compared between networks, not read alone.
- **Decisions:** fixes aimed at a nuisance (height, brightness, flips) can give a few points at most, so we drop
  them. We try fixes that make the background useless for matching two crops of a photo (task 18).

### Task 18: Make the background useless for matching crops
- **Did:** two changes to the student's crops; the teacher and the loss are unchanged.
  - **P1, `--paste`:** half of the small crops of photo A are shrunk to 40-75% of their side and pasted, with soft
    edges, on a small crop of another photo B. The student must still give the teacher's output for A. This is close
    to CP2 (arXiv 2203.11709), which pastes random crops for a segmentation loss.
  - **P2, `--swap-from 30`:** from epoch 30, half of the student's large crops keep only the teacher's attention mask
    on that crop (the 60% rule we score with); the rest is taken from a crop of another photo. Ryali et al. (2021,
    arXiv 2103.12719) and DiLo (arXiv 2004.06638) swap backgrounds with masks from a separate saliency model; we found
    no paper that takes the mask from the network's own attention during training, but did not search exhaustively.
  - A screen first: seed 0, 100 epochs, against our DINO trained for 100 epochs. We decide on the attention on the
    animal (at least 1.7), the class token's animal-minus-background number (above 0) and mask IoU (at least 40%),
    which vary less between seeds than CorLoc. A fix that passes is then trained with 3 seeds for 200 epochs and judged
    by the rule above.
- **Checked (screen, seed 0, 100 epochs, A100, about 73-75 minutes each):**

  | | CorLoc | mask IoU | attention on the animal | class token: animal minus background | object margin | split follows the animal |
  |---|---|---|---|---|---|---|
  | our DINO, 100 epochs | 49.2 | 34.4 | 1.30 | -0.35 | 0.45 | 0.44 |
  | P1 paste | 71.1 | 20.3 | 1.06 | +0.16 | 0.73 | 0.64 |
  | P2 background swap | 43.8 | 26.6 | 1.12 | -0.40 | 0.45 | 0.44 |

  P1's CorLoc is higher at every block from block 3 on (64-74% against 50-56%). It holds on upside-down photos
  (73.4%) and for cats and dogs (76.3%, 68.9%). Its boxes are not larger (median 1.17 times the correct box, against
  1.22), and no patch takes most of the attention (the largest share is 1.7%). But its attention map got worse, so
  P1 fails two of the screen's rules we fixed in advance (attention at least 1.7, mask IoU at least 40%) while
  CorLoc rose by 22 points. P2 is no better than our DINO on any number.
- **Decisions:** we drop P2. Its mask probably covers most of each crop, because our attention is spread out. We
  confirm P1 despite the failed rules, because the main score (CorLoc) moved far more than the seeds vary (about 3
  points). We train it with 3 seeds for 200 epochs and judge it by the rule fixed in advance, against our 200-epoch
  DINO. We will report its mask IoU, which is worse. Why pasting helps the keys but not the attention is still open.

### Task 19: Confirm P1 (paste) with 3 seeds
- **Did:** `--paste`, seeds 0, 1, 2, 200 epochs, A100 80GB PCIe, 2:29-2:31 hours each. Scored on the practice photos,
  then once on the 3,662 test photos.
- **Checked:**

  | Test photos | seed 0 | seed 1 | seed 2 |
  |---|---|---|---|
  | CorLoc, our DINO | 52.8 | 48.1 | 45.5 |
  | CorLoc, P1 paste | 69.3 | 66.3 | 70.6 |
  | mask IoU, our DINO | 38.3 | 26.7 | 25.5 |
  | mask IoU, P1 paste | 24.1 | 23.4 | 23.4 |

  The whole-photo box gets 53.4%, the official DINO 95.8% (mask IoU 55.9%). On the practice photos P1 gets 71.7%,
  69.7%, 73.3% (our DINO 54.3%, 48.3%, 48.2%). It holds on upside-down photos (68.8-73.9%), cats and dogs, without
  larger boxes or artifact patches. Its object margin is 0.71-0.73 (our DINO 0.50), and the class token's
  animal-minus-background number is about 0 (our DINO -0.27, official DINO +0.62).
- **Result by the rule fixed in advance:** P1 **improves** (each seed beats each seed of our DINO) and **localizes**
  (each seed beats the whole-photo box). Its mask IoU is worse than our DINO's in every seed: pasting helps the patch
  keys, which TokenCut reads, but makes the class token's attention flatter (attention on the animal 1.06-1.09,
  our DINO 1.15-1.45).
- **Also checked (scored once, no decision depends on them):**

  | | 20-NN on Imagenette | VOC07 CorLoc | TokenCut patches as a mask, IoU (practice photos) |
  |---|---|---|---|
  | our DINO, seeds 0, 1, 2 | 80.9, 81.5, 81.7 | 31.1, 31.5, 28.4 | 35.9, 30.6, 29.4 |
  | P1 paste, seeds 0, 1, 2 | 79.3, 78.8, 79.5 | 40.0, 40.6, 41.3 | 51.6, 51.2, 55.9 |
  | official DINO | 99.1 | 68.6 | 88.7 |

  The whole-photo box gets 30.8% on VOC07, which has several objects per photo and played no part in any decision:
  our DINO is no better than it, P1 is about 10 points better. P1 costs about 2 points of 20-NN accuracy. Its worse
  masks come from the attention only: TokenCut's object patches, used as a mask as in the TokenCut paper, are much
  better than our DINO's. We keep the attention mask as our reported mask, the rule fixed in advance, and report this
  one beside it. Reruns of `scripts/test_hypotheses.py` with this added gave the same numbers as before.

### Task 20: Why does pasting help?
- **Did:** two ablations of P1, seed 0, 100 epochs, compared with P1 (71.1%) and our DINO (49.2%) at 100 epochs.
  `--paste grey` pastes the shrunk crop on the mean colour instead of another photo: if it does as well as P1, the
  gain comes from zooming out, not from the other photo's scene being useless. `--paste hard` leaves out the soft
  edges, to see whether they cause the flatter attention.
- **Checked (`--paste grey`, A100, 73 minutes):** CorLoc 50.0% (our DINO 49.2%, P1 71.1%), TokenCut mask IoU 33.5%
  (33.6%, 55.7%), object margin 0.38 (0.45, 0.73), split follows the animal 0.43 (0.44, 0.64). Shrinking alone does
  nothing: the gain needs another photo's scene around the pasted crop, as the idea behind P1 predicts. Pasting on
  grey also makes the attention mask worse (24.7%, attention on the animal 1.19), so the flatter attention comes from
  the shrinking and pasting, not from the other photo.
- **Checked (`--paste hard`, A100, 74 minutes):** CorLoc 70.5% (P1 71.1%), TokenCut mask IoU 54.3% (55.7%),
  object margin 0.69 (0.73). The soft edges do not matter for finding the object. The attention mask is even worse
  (16.3%, attention on the animal 1.00, P1 20.3% and 1.06), so the soft edges are not what flattens the attention;
  they slightly reduce it.
- **Decisions:** P1 works because the student must give photo A's code when most of what it sees is another photo:
  a crop of a plain grey background gives no gain. We keep P1 as it is (soft edges). Why every kind of pasting
  flattens the class token's attention is still open: the attention mask, as defined in our rules, gets worse with
  P1, while TokenCut's boxes and masks get much better.

### Task 21: Does P1 need its one-photo target?
- **Did:** `--paste mixed` pastes as P1 does, but the target of a pasted crop is mixed as in Un-Mix (Shen et al.,
  arXiv 2003.05438) and i-Mix (Lee et al., arXiv 2010.08887): the teacher's output for photo A weighted by A's share
  of the crop, plus the output for photo B weighted by the rest. A mixed target can be matched by averaging the whole
  crop, so it should not force the network to tell A's pixels from B's. Fixed before training: if CorLoc (seed 0, 100
  epochs) is at most 55%, P1 needs its one-photo target; if at least 65%, pasting alone is enough.
- **GPU:** trained on a P100 (the A100 budget is used). The run is compared per epoch, not per GPU-hour. Checked
  first: P1 with seed 0 on a P100 gave the same loss and teacher entropy as on the A100, within 0.0005, for 5 epochs
  (epoch 5: 10.9654 and 10.6949 on both), at 4.4 minutes per epoch (A100: 0.73).
- **Checked (P100, 7 h 16 min, seed 0, practice photos):**

  | 100 epochs, seed 0 | CorLoc | TokenCut mask IoU | object margin | split follows the animal | class token: animal minus background | attention mask IoU |
  |---|---|---|---|---|---|---|
  | our DINO | 49.2 | 33.6 | 0.45 | 0.44 | -0.35 | 34.4 |
  | paste, mixed target | 48.2 | 31.1 | 0.51 | 0.48 | -0.38 | 20.2 |
  | P1: paste, one-photo target | 71.1 | 55.7 | 0.73 | 0.64 | +0.16 | 20.3 |

- **Result by the rule fixed before training:** 48.2% is below 55%, so P1 needs its one-photo target. The mixed run
  pastes in the same way as P1; only the target differs, and the whole gain is gone. The attention mask gets as bad as
  P1's, so pasting flattens the attention even when it does not help to find the object.
- **What this does not show:** it is one seed. The result fits our explanation (a mixed target can be matched without
  telling the two photos apart), but we did not measure that separation directly.

### Task 22: Compare P1 with earlier work, and write it up
- **Did:** read the method sections of the papers closest to P1, drew three figures from the saved scores
  (`scripts/figures.py`) and wrote a draft report section, [report-improvement.md](report-improvement.md). Tests:
  `tests/test_figures.py`.
- **Checked:**
  - **Keeping the target of one photo is not new.** DiLo, Ryali et al., InsLoc, CP2 and RegionCL do it. But the first
    two cut out the object with a saliency method, and the other three read the features inside the known box or mask.
    HEXA, Un-Mix and SDMP give no such hint, but mix the target. We found no method with a random crop, a one-photo
    target and no hint. Our search was not exhaustive, so we do not claim to be first.
  - **SDMP (arXiv 2206.07692) is the closest:** it mixes half of DINO's small crops, with a mixed target. Our mixed
    control (task 21) resembles it.
  - **That self-supervised networks rely on the background is known** (DiLo). What we add is the test at small scale and
    the controls.
  - **The first block separates the runs that localize from the others:** its attention on the animal is 1.43-1.61 in
    all five runs with P1 (3 seeds at 200 epochs, soft and hard edges at 100), and 0.95-1.09 in our DINO (3 seeds, and
    100 epochs), paste on grey and the mixed target.
- **Decisions:** the report claims the diagnosis at small scale and the two controls, not a new augmentation.

### Task 23: Paste only the object (P3)
- **Goal, set by Viet:** come close to the official DINO (97.0% CorLoc on the practice photos) without cheating: at
  least 90%. Known ideas may be combined, with credit.
- **Why P3:** P1 pastes a piece of photo A together with A's own background, so nothing teaches the network to tell
  the object from its own background. More training does not fix this: P1 gets 71.1% after 100 epochs and 69.7-73.3%
  after 200. P3 uses P1's own TokenCut masks to paste only the object. No labels and no official weights are used.
- **Did:** `scripts/find_objects.py` finds the object in every Imagenette training photo with a trained network;
  `--objects` trains from scratch with these masks. The teacher still sees whole photos.
- **Checked (masks from P1, seed 0, 100 epochs):** on the practice photos 61% of the masks have an IoU above 0.5, but
  21% are wrong (below 0.2). Wrong masks often lie along the photo's edge. Leaving out masks that cover more than 20%
  of the edge keeps 77% of the practice photos, with 7% wrong, and 82% of the training photos. In those, 82% of
  random small crops are at least 20% object. A photo or crop that fails either check is pasted whole, as in P1.
- **Problems:** a new test found that the mask faded the edge of a pasted crop a second time. Fixed before any run
  started.
- **Runs (P100, seed 0, 100 epochs each):**

  | Run | Change from P1 | Question |
  |---|---|---|
  | object100 | pastes only the object | does P3 beat P1? |
  | objectlarge100 | same, also on the student's large crops | does it help more on large crops? |
  | teacherobject100 | same as object100, and the teacher sees only the object, on grey | is the background in the target what holds us back? (as in VINO, arXiv 2603.07222) |
  | pastelarge100 | P1 on the large crops too | does a stronger P1 do it? |
  | pasteall100 | P1 on all small crops, not half | same |
  | objectofficial100 | object100 with the official DINO's masks | how far could better masks take us? Diagnostic only, never reported as our model |

- **Audit:** an independent reviewer accepted P1 with conditions; findings and fixes are in
  [milestones.md](milestones.md). They changed the choice of methods to all 3,673 practice photos.
- **Baselines on all 3,673 practice photos** (CorLoc, seeds 0, 1, 2; whole photo 54.2%, official DINO 96.0%): our DINO
  52.6, 48.0, 48.8%; P1 69.2, 67.6, 70.1%, mean 68.9%, the same as on the test photos (68.8%). So the 2.8 points that
  P1 seemed to lose on the test photos came from the first 1,000 practice photos, which cover 21 of 37 breeds. P1
  with 100 epochs, seed 0: 69.4%.
- **Killed jobs:** Cheaha sometimes kills jobs, so `scripts/train_dino.py` now saves its state after every epoch and
  goes on from there. Checked by killing a P1 run after epoch 1: epoch 2 then gave a loss of 10.911 (10.909 without
  the kill; the random crops differ). The first four runs below started before this change.
- **Rule fixed before the runs:** a variant goes on only with at least 77% CorLoc on the practice photos, clearly above
  P1's 67.6-70.1% (first set against P1's 69.7-73.3% on the first 1,000 photos, and kept for all 3,673). With six runs one can win by luck, so the winner is repeated with seeds 1 and 2. The test photos are
  scored once, after that. The total training of all rounds is reported.
- **Problem: two runs collapsed.** By epoch 21 the KL of objectlarge100 was 0.05 (P1: 0.39), and by epoch 16 that of
  teacherobject100 was 0.02: the teacher's output was nearly flat for every photo. Stopped both. A likely cause is the
  teacher's temperature, which rises from 0.04 to 0.07 over 30 epochs and flattens its output; these two have the hardest
  tasks. They run again with the temperature kept at 0.04 (`--teacher-temp 0.04`), as objectlarge100t04 and
  teacherobject100t04. objectofficial100 was cancelled at its start: its result may not steer our choices, and it took
  the place of a run that can count.
- **Look at epoch 20** (all practice photos, seed 0; to check for collapse, not to choose the epoch we score):

  | Epoch 20 | P1 | object100 | pasteall100 | pastelarge100 | objectlarge100 (stopped) |
  |---|---|---|---|---|---|
  | CorLoc | 56.2 | 57.2 | 66.8 | 54.8 | 50.8 |
  | attention mask IoU | 19.0 | 22.1 | 36.2 | 25.6 | 14.1 |

  Pasting all small crops looks best so far, so we added objectall100: all small crops, objects only.

- **Results after 100 epochs** (all 3,673 practice photos, seed 0 only):

  | Run | CorLoc | Attention mask IoU |
  |---|---|---|
  | P1 | 69.4 | 20.1 |
  | object100 (P3) | 67.8 | 17.5 |
  | pasteall100 | 73.3 | 33.8 |
  | pastelarge100 | 74.5 | 34.2 |

- **P3 did not help.** It is 1.6 points below P1, within the spread of P1's seeds, so there is no sign that the
  object's own background is what holds P1 back. This was the reason for P3. Two runs with object masks are still going.
- **More pasting looks better,** on small or on large crops, by 4-5 points with one seed each. Neither reaches the 77%
  fixed before the runs, so neither goes on to more seeds alone.
- **The epoch 20 look misled us about pastelarge100:** it was below P1 then and is the best now.
- **Decisions:** stopped objectall100 after 15 minutes, because it builds on P3. Started instead, chosen after seeing these
  scores: pastealllarge100 (all small crops, and all of the student's large crops) with the usual temperature, the same with
  0.04, and pastelarge100 with 0.04, which shows what the temperature does alone. The 77% rule stays.
- **Where the runs still fail:** CorLoc on the practice photos, split into five equal groups by how much of the photo the
  animal's box covers (seed 0):

  | Box / photo | under 32% | 32-46% | 46-59% | 59-72% | over 72% |
  |---|---|---|---|---|---|
  | official DINO | 97.4 | 98.4 | 97.4 | 96.5 | 90.3 |
  | our DINO (200 epochs) | 18.6 | 41.3 | 63.9 | 71.9 | 67.3 |
  | P1 | 34.4 | 71.4 | 81.9 | 84.9 | 74.6 |
  | pasteall100 | 34.1 | 75.5 | 88.0 | 86.0 | 83.0 |
  | pastelarge100 | 32.8 | 76.7 | 88.0 | 88.7 | 86.1 |

  The two better runs gain on every group except the smallest animals, where they are no better than P1 and about 64
  points below the official DINO. That group alone holds about 13 of the 21.5 points between pastelarge100 and the
  official DINO. So 90% is out of reach without fixing small animals.

- **Problem, a baseline we had missed: a fixed box in the middle of every photo beats all our networks.** On the
  practice photos a central box with 75% of the photo's width and height gets 75.4%, and the best one we tried (65% x
  80%, chosen with the practice labels) 77.5%. Until now we compared only with a box around the whole photo (54.2%).
- **How we found it:** the boxes of the runs on small animals. 84-89% of the failures cover the animal but are too big. The
  median box covers 0.49-0.50 of the photo when the animal's own box covers 0.23. Our boxes hardly follow the animal: the
  correlation between the size of our box and of the right one is 0.19-0.24 (official DINO 0.81).

  | Practice photos, seed 0 | CorLoc | boxes shuffled between photos | on the 826 photos where the best fixed box fails |
  |---|---|---|---|
  | official DINO | 96.0 | 52.0 | 96.7 |
  | P1 | 69.4 | 51.5 | 38.9 |
  | pasteall100 | 73.3 | 57.8 | 36.4 |
  | pastelarge100 | 74.5 | 60.3 | 34.7 |

- **So the gain from more pasting is not better localization.** The boxes became more alike, which suits photos with the
  animal in the middle. Where that guess is wrong, both runs are worse than P1. This replaces the "more pasting looks
  better" above.
- **Decisions:** from now on every method is also scored on those 826 photos, and must beat the best fixed box (rules
  10 and 11 in [milestones.md](milestones.md)). No more pasting variants. Next: score our DINO and all P1 seeds the same way, and find
  out where the preference for the middle comes from.
- **P1's own gain is real, but smaller than CorLoc says.** All practice photos; "hard" are the 826 photos where the best
  fixed box fails; "above shuffled" is CorLoc minus that of the same boxes shuffled between photos:

  | | CorLoc | hard | above shuffled |
  |---|---|---|---|
  | untrained | 42.1 | 24.5 | 11.9 |
  | our DINO, seeds 0 / 1 / 2 | 52.6 / 47.9 / 48.7 | 25.3 / 22.9 / 20.8 | 11.6 / 9.4 / 8.7 |
  | P1, seeds 0 / 1 / 2 | 69.2 / 67.6 / 70.1 | 37.9 / 38.5 / 47.3 | 19.5 / 19.6 / 23.6 |
  | official DINO | 96.0 | 96.7 | 43.9 |

  Each P1 seed beats each DINO seed on the hard photos. Our DINO without pasting is no better there than an untrained
  network. Part of P1's gain in CorLoc is boxes that suit the dataset better in general (shuffled: 46-50% against 39-41%).
- **Next test:** `scripts/test_position.py` takes the part of the keys that all photos share at a position out of the
  keys, measured on Imagenette without labels. If the boxes then follow the animal better, position is the cause.
- **Stopped both pastealllarge100 runs at epoch 8:** their KL was 0.02 and 0.04 and still falling (pasteall100 0.16,
  pastelarge100 0.13 at that epoch), so they were near a collapse, though the one with temperature 0.04 might have
  recovered, as teacherobject100t04 did. More pasting is no longer a direction we follow, so their scores would not have
  changed a decision. pastelarge100t04 goes on: objectlarge100t04 must be compared with it.
- **Position is not the cause.** CorLoc / CorLoc on the hard photos, all practice photos, seed 0:

  | | keys, unchanged | shared position part removed | shared position part alone |
  |---|---|---|---|
  | our DINO | 52.6 / 25.3 | 51.2 / 26.9 | 10.8 / 5.7 |
  | P1 | 69.2 / 37.9 | 57.8 / 32.8 | 69.0 / 3.8 |
  | pastelarge100 | 74.5 / 34.8 | 50.5 / 31.6 | 76.5 / 10.9 |
  | official DINO | 96.0 / 96.7 | 87.7 / 95.3 | 75.9 / 11.1 |

  - Removing it does not help P1 anywhere, so this is not a way to read out better boxes.
  - The position part alone, which is the same for every photo, gets 69.0% for P1 and 76.5% for pastelarge100: as much as
    the networks themselves. Without it, pastelarge100 is below P1 on both scores.
  - The official DINO keeps 95.3% on the hard photos without position: it finds the animal by its content. Our networks'
    content is too weak.
- **Next test:** `scripts/probe_boxes.py` fits a linear classifier with the correct masks on half of the practice photos
  and draws boxes on the other half. It is a diagnostic, never a result. High on the hard photos: the animal is in the
  features and we need a better way to read or sharpen them. Low: the features must get better, by training.
- **P3 did not help in any form** (all practice photos, seed 0): objectlarge100t04 68.4%, teacherobject100t04 65.4%, against 69.4%
  for P1. Both trained without collapse this time. P3 is closed.
- **The animal is in P1's features, and TokenCut misses much of it.** CorLoc / CorLoc on the hard photos with a linear
  classifier on the last block's keys (correct masks of the other half of the practice photos; a diagnostic, not a result):

  | | TokenCut (no labels) | classifier (correct masks) |
  |---|---|---|
  | our DINO | 52.6 / 25.3 | 77.2 / 54.0 |
  | P1 | 69.2 / 37.9 | **86.1 / 68.3** |
  | pastelarge100 | 74.5 / 34.8 | 79.9 / 57.7 |
  | trained with labels (Imagenette categories) | not scored here | 75.4 / 62.2 |
  | official DINO | 96.0 / 96.7 | 96.8 / 96.4 |

  The patch's position alone gets 38.3 / 25.8 and an untrained network 7.3 / 9.7. P1 has the best features of our
  networks on this test too, and pastelarge100 is clearly behind it, though its CorLoc was higher.
- **What this says about the goal:** a better way to read P1 could give up to about 86%. For 90% the features must improve too.
- **Next test:** `scripts/learn_objects.py`, the same classifier without labels: it learns from P1's own TokenCut masks on
  the Imagenette photos. The idea is from FOUND (arXiv 2212.07834) and SelfMask (arXiv 2203.12614). Its readout must
  also be given to our DINO and the official DINO, so that the comparison stays fair.
- **First result of the learned classifier, P1 seed 0 (200 epochs), all practice photos, no labels:**

  | | CorLoc | hard photos | size correlation |
  |---|---|---|---|
  | TokenCut | 69.2 | 37.9 | 0.28 |
  | classifier on the keys, round 1 / 2 / 3 | 81.8 / 82.2 / 82.4 | 46.4 / 48.4 / 49.2 | 0.55 / 0.55 / 0.53 |
  | classifier on blocks 6, 9, 12, round 1 / 2 / 3 | 80.3 / 80.9 / 81.1 | 44.8 / 45.2 / 45.2 | 0.54 |
  | with correct masks (limit of this readout) | 86.1 | 68.3 | |

  It is above the best fixed box (77.5) and better on the hard photos. Its boxes are still too big (median 0.66 of the
  photo, the right ones about 0.53). Not a milestone yet: seeds 1 and 2, our DINO and the official DINO with the same
  readout, an audit and the test photos are missing.
- **Seeds 1 and 2, and the same readout for the others** (keys, round 1; practice photos, CorLoc / hard photos):

  | | TokenCut | learned classifier |
  |---|---|---|
  | P1, seeds 0 / 1 / 2 | 69.2 / 67.6 / 70.1 | 81.8 / 79.5 / 78.1, mean 79.8 |
  | the same, hard photos | 37.9 / 38.5 / 47.3 | 46.4 / 47.1 / 55.3, mean 49.6 |
  | our DINO, seed 0 | 52.6 / 25.3 | 71.4 / 45.2 |
  | official DINO | 96.0 / 96.7 | 98.9 / 97.0 |

  - Rounds 2 and 3 and the features of more blocks change the mean little, so we keep the simplest: last block's keys, one
    round. This choice was made with the practice labels.
  - **The readout helps our plain DINO as well,** by 19 points. On the hard photos P1 is then only 1 point ahead of it for
    seed 0. Whether pasting still matters with this readout has to be shown with seeds 1 and 2 of our DINO.
- **Second audit** (findings in [milestones.md](milestones.md)): accepted with conditions. An off-centre fixed box gets 79.0%,
  so 79.8% at IoU 0.5 is no proof of beating fixed boxes; at IoU 0.7 it is clear (53.6 against 38.7). "Hard" now means the
  771 photos where this box fails; the tables above use the older 826. Also, the median box of 0.66 above is of round 3; round 1
  has 0.68.
- **Did:** `scripts/learn_objects.py` keeps only the chosen version (keys, one round) and has the three controls the
  audit asked for, VOC07, mask IoU, upside-down photos and the time it takes. The classifier now draws other random cuts than
  before, so its scores can differ slightly.
- **Controlled run of the learned classifier** (all practice photos; hard: the 771 photos where the 79.0% box fails):

  | | CorLoc | hard | IoU 0.7 | mask IoU |
  |---|---|---|---|---|
  | P1, seeds 0 / 1 / 2 | 81.4 / 79.7 / 78.0, mean 79.7 | 43.1 / 45.3 / 54.5 | 54.1 / 53.2 / 51.5 | 67.9 / 65.8 / 62.7 |
  | our DINO, seeds 0 / 1 / 2 | 70.4 / 54.7 / 63.3, mean 62.8 | 44.2 / 43.2 / 45.1 | 43.2 / 31.9 / 38.6 | 53.3 / 42.3 / 49.1 |
  | official DINO | 98.8 | 96.6 | 90.6 | 89.8 |

  - Pasting still matters with this readout: each P1 seed beats each seed of our DINO. But on the hard photos seeds 0 and 1
    of P1 are no better than our DINO.
  - Controls for P1, seeds 0 / 1: the largest group with TokenCut 70.9 / 69.2; position only 64.1 / 66.3 (hard: 11.5 /
    10.0); without the edge rule 77.6 / 73.5 (hard: 47.3 / 48.5). So the gain is not due to the choice of group
    or the position. (Corrected on 24 Dec, with three seeds: about half of it, 5 of 11 points, is due to the edge rule,
    which costs 2 points on the hard photos.)
  - 79.7% is not clearly above the best fixed box (79.0%), so this alone is not recorded.
- **Next step, running:** `scripts/train_objects.py` trains the network itself on its own masks, with half of the photos
  shrunk and pasted together with their masks. Seed 0, with two ablations: without pasting, and only a new linear layer.
- **Training the network on its own masks did not help** (P1 seed 0, 20 epochs, one round, all practice photos):

  | | CorLoc | hard | IoU 0.7 | mask IoU |
  |---|---|---|---|---|
  | the linear classifier that made the masks | 81.4 | 43.1 | 54.1 | 67.9 |
  | network trained on them, with shrinking and pasting | 78.9 | 43.6 | 53.8 | 67.7 |
  | without pasting | 79.6 | 44.7 | 55.0 | 68.3 |
  | only a new linear layer | 79.2 | 43.8 | 51.2 | 65.1 |

  It repeats the masks it was given. Even small objects with known masks do not help on the hard photos.
- **Step back.** With correct masks P1's features reach 86% (68% on the hard photos), so better features are needed for
  90%. The official DINO saw about 1.28 million photos, ours 9,469. **Test: how much depends on the number of photos?** P1
  with 2,367 and 4,734 photos (`--photos`), repeated so that all runs have the same number of steps, against P1 with all
  9,469 (paste100_s0). We compare the probe with correct masks, TokenCut and the learned classifier. If the scores still
  rise steeply up to 9,469, more photos would help more than more tricks.
- **A second round of training on its own masks does not help either:** 78.8% (hard 44.9, IoU 0.7 53.2). Closed.
- **VOC07, played no part in any choice** (CorLoc; the 79.0% pet box gets 41.0% here). TokenCut / learned classifier: P1 40.0 / 46.9,
  40.6 / 46.6, 41.3 / 47.4 for seeds 0, 1, 2; our DINO 31.1 / 42.0 and 31.5 / 37.3 for seeds 0 and 1 (seed 2 and the
  official DINO still running). On VOC07 photos where that box fails, our DINO (22.5, 24.8) is as good as P1 (20.9, 21.9, 26.6).
- **Reference for the test of the number of photos** (P1, 9,469 photos, 100 epochs, seed 0): TokenCut 69.4 (hard 37.2),
  learned classifier 79.0 (42.3), classifier with correct masks 83.7 (62.9). With 200 epochs the last one is 86.1
  (66.7), so longer training may improve the features, which TokenCut did not show. One seed.
- **Viet's point on more data:** showing that DINO works with more photos only repeats the DINO paper. The question
  stays how to get more out of a small dataset; the test of the number of photos is a diagnosis, not the solution.
- **Added, agreed with Viet:** our DINO without pasting on the same 2,367 and 4,734 photos, scored in the same way, against
  base100_s0 with all photos. This shows whether P1's lead grows, stays or shrinks with fewer photos.
- **VOC07 complete** (CorLoc, TokenCut / learned classifier): P1 mean 40.6 / 47.0; our DINO seed 2 28.4 / 39.8, mean 30.3 / 39.7;
  official DINO 68.6 / **64.5**. So the learned classifier helps all six of our networks but makes the official DINO 4 points
  worse here, although it helped it on the pet photos (96.0 to 98.8). It is a better readout for weak features and for
  photos with one main object, not a better readout in general. A likely reason, not tested: it takes the largest group, and VOC07
  photos often show several objects.
- **Our DINO with all photos, 100 epochs, seed 0 (reference for the data test):** classifier with correct masks 73.8 (hard 51.6), against
  83.7 (62.9) for P1. So P1's features hold more about the animal on the hard photos too, which the learned classifier
  does not bring out yet (it is about equal for both there). One seed.
  Learned classifier: 44.4 (hard 44.0), **below** TokenCut's 48.4 (hard 20.1); P1 with the same 100 epochs gets 79.0
  (42.3). So the classifier does not always help: it learns from the network's own TokenCut masks, and those of plain DINO
  are poor (our DINO with 200 epochs varies from 54.7 to 70.4 with it).
- **Control pastelarge100t04** (P1 also on large crops, temperature kept at 0.04; seed 0, 100 epochs; CorLoc / hard, on the 771
  photos):

  | | TokenCut | learned classifier | correct masks (diagnostic) |
  |---|---|---|---|
  | P1 | 69.4 / 37.2 | 79.0 / 42.3 | 83.7 / 62.9 |
  | also on large crops | 74.5 / 33.1 | not run | not run |
  | also on large crops, temperature 0.04 | 72.4 / 46.7 | 78.7 / 54.0 | 83.6 / 63.7 |

  - With the same pasting, 0.04 gives 14 points more on the hard photos than the rising temperature. It is no better
    than P1 in total, and its features are no better with correct masks. What changes is how easily the animal is found
    without labels.
  - One seed. P1's own seeds differ as much on the hard photos (43.1 / 45.3 / 54.5 with the learned classifier), so this
    decides nothing yet. objectlarge100t04 (68.4) is below its proper control, so P3 stays closed.
- **Data test, P1 half** (seed 0, 100 epochs' worth of steps, CorLoc / hard):

  | Photos | TokenCut | learned classifier | correct masks (diagnostic) |
  |---|---|---|---|
  | 2,367 | 68.6 / 41.1 | 76.0 / 46.7 | 83.6 / 63.2 |
  | 4,734 | 75.4 / 43.3 | 80.5 / 45.9 | 83.7 / 62.1 |
  | 9,469 | 69.4 / 37.2 | 79.0 / 42.3 | 83.7 / 62.9 |

  P1's features do not improve with more photos in this range, at this number of steps. **Our guess that the number of photos
  is the limit is wrong here.** TokenCut's masks and the learned classifier used all 9,469 photos in each row.
- **Data test complete** (seed 0, same number of steps, CorLoc / hard):

  | Photos | | TokenCut | learned classifier | correct masks (diagnostic) |
  |---|---|---|---|---|
  | 2,367 | our DINO | 48.5 / 21.9 | 47.1 / 38.8 | 71.8 / 47.2 |
  | | P1 | 68.6 / 41.1 | 76.0 / 46.7 | 83.6 / 63.2 |
  | 4,734 | our DINO | 51.0 / 23.6 | 50.0 / 41.8 | 75.3 / 49.3 |
  | | P1 | 75.4 / 43.3 | 80.5 / 45.9 | 83.7 / 62.1 |
  | 9,469 | our DINO | 48.4 / 20.1 | 44.4 / 44.0 | 73.8 / 51.6 |
  | | P1 | 69.4 / 37.2 | 79.0 / 42.3 | 83.7 / 62.9 |

  - By the rule set before the runs, P1's lead stays with fewer photos: 20 / 24 / 21 points with TokenCut and 12 / 8 / 10
    with correct masks. On every total score P1 with 2,367 photos beats our DINO with all 9,469.
  - Neither method clearly gains from more photos in this range. So this is not "P1 needs less data to catch up": pasting
    helps by about the same amount at each size.
  - One seed each; the claim needs seeds 1 and 2.
- **Proposal, not submitted: is the length of training the limit?**
  - Why: with 200 instead of 100 epochs the correct-mask score rises for P1 (83.7 to 86.1) and for our DINO (73.8 to
    77.2), seed 0. The number of photos does not matter, so the number of steps is the next candidate.
  - Run: P1, seed 0, 400 epochs, nothing else changed. About 29 hours on one P100 (saved after each epoch).
  - What each result means: correct masks at 88% or more, and the learned classifier above 81.4: length is a lever, repeat it
    with our DINO at the same length and more seeds. Below 87%: training longer is closed, and the method or network must
    change. In between: undecided, no more seeds without a new reason.
  - What to expect: about 88-89% with correct masks if the trend holds. This alone would not give 90% without labels.
- **Approved by Viet and submitted:** (1) the frozen learned classifier on the Pet test photos, once: P1 seeds 0, 1, 2, with
  our DINO (3 seeds) and the official DINO as references in the same pass; the lower of the practice and test means sets the
  range. (2) P1 with 400 epochs, seed 0, as proposed above.
- **Test photos, scored once** (CorLoc; fixed box chosen on the practice photos: 76.6%). P1 with the learned classifier, seeds 0 / 1 / 2:
  81.2 / 78.5 / 77.5, **mean 79.1**; hard 47.2 / 48.7 / 55.7; IoU 0.7 mean 53.4 (fixed box 37.4). TokenCut on the same networks
  69.3 / 66.3 / 70.6, as in our earlier test scoring. Against the fixed box +2.4 (95% interval over photos 1.1 to 3.8).
  The reviewer checks the conditions before it is recorded.
- **First milestone recorded: 70-79%.** P1 with the learned classifier, 79.7% on the practice and 79.1% on the test photos. The
  reviewer recomputed it and accepted it with caveats, listed in [milestones.md](milestones.md). The two main ones: at IoU
  0.5 it does not reliably beat a fixed box, and about half of its gain over TokenCut comes from the edge rule.
- **Search for new ideas, asked by Viet (24 Dec),** aimed at the main failure: boxes too big, small animals missed. Read in the papers:
  - **CP2** (Wang et al., ECCV 2022, arXiv 2203.11709) also pastes a crop on other photos, and adds a loss on patches: those of
    the pasted piece must match each other across two views and differ from the background's. With ViT-S it was only used to continue from
    a trained DINO, never from scratch, and not scored on finding objects. This loss alone was worse than its baseline there (ResNet-50).
  - **SelfPatch** (CVPR 2022, arXiv 2206.07990): a loss on neighbouring patches improves DINO ViT-S/16 on segmentation (38.3 to
    41.2 mIoU on ADE20K), with the whole of ImageNet.
  - **Early convolutions** (arXiv 2106.14881): a convolutional start helps ViTs with short training; no result for
    self-supervised or small-data training found in the part read. **CutMix with instance discrimination** (arXiv 2201.10728) beats DINO on 2,040 photos for
    classification (79.9 against 64.1).
- **Cheap check first, no training** (`scripts/combine_readouts.py`, practice photos, P1 and our DINO, 3 seeds each, under an hour of P100
  each): does the classifier find small animals better when it reads each photo at 2/3, 1 and 1.5 times its size and mirrored,
  or when the three seeds vote together?
  - Rule fixed before the run: an idea goes on if the learned classifier gains at least 3 points on the hard photos over the mean of the three
    seeds and loses nothing in CorLoc. With correct masks the same table shows whether 90% is reachable this way.
  - If several seeds together pass, the cost of three trainings counts, and our DINO gets the same. One setting only; the sizes are not tuned.
- **Result of the check** (practice photos, CorLoc / hard / IoU 0.7; "one network" is the mean of the three seeds; the usual scores of
  `learn_objects.py` came out the same, so the script agrees with it):

  | | P1, no labels | P1, correct masks (diagnostic) | our DINO, no labels | our DINO, correct masks |
  |---|---|---|---|---|
  | one network, as before | 79.7 / 47.6 / 53.0 | 85.5 / 65.3 / 62.7 | 62.8 / 44.2 / 37.9 | 77.7 / 55.0 / 53.8 |
  | one network, several sizes | 80.8 / 49.8 / 55.6 | 85.6 / 66.1 / 61.2 | 64.8 / 46.5 / 40.1 | 78.2 / 55.0 / 53.3 |
  | three networks together | 81.2 / 49.8 / 55.3 | 86.4 / 67.1 / 63.2 | 66.7 / 48.9 / 41.3 | 79.9 / 57.7 / 56.2 |
  | both | 82.1 / 51.2 / 57.6 | 85.8 / 66.7 / 61.3 | 67.5 / 50.5 / 43.3 | 79.4 / 57.2 / 55.4 |

  - **Neither idea reaches the 3 points on the hard photos** (+2.2 and +2.1). Both together do (+3.5), but the rule did not say how
    to treat them together, so this is not counted as a pass. It would also cost three trainings.
  - Several sizes give a small gain without labels for all six networks (CorLoc +0.6 to +2.5), so the effect is probably real.
  - **With correct masks almost nothing changes (at most 86.4%).** So 90% is not reachable by reading P1 better in these ways: the features
    must improve.
  - **Decision:** neither goes on now, and the recorded method stays as it is. Several sizes may be added to a later, better
    network, for all networks alike, if this is fixed before the test photos are scored.
- **Proposed to Viet, waiting for an answer:** P1 with a loss on patches as in CP2; one run, seed 0, 100 epochs, against pastelarge100t04.
- **Approved by Viet: P1 with CP2's patch loss** (`--patch-contrast`; run pastecp100t04, seed 0, 100 epochs, about 8 hours of P100).
  - **Question:** do the features find the animal better if patches learn directly which of them belong together? P1 trains only
    the class token, and reading P1 better stops at about 86% with correct masks.
  - **How:** the student's pasted large crops (half of them, as in the control) get a second loss: their pasted patches must be like
    the pasted patches of the photo's other large crop, which the teacher sees on a third photo, and unlike that photo's
    patches. Equation 2 of CP2 with its values (temperature 1, weight 0.2, projection 512-512-128), not tuned. Different from
    CP2: trained from scratch, DINO's loss instead of MoCo's, and the target for the class token is still the whole photo.
  - **Control:** pastelarge100t04, the same without this loss: TokenCut 72.4 / 46.7, learned 78.7 / 54.0, correct masks 83.6 / 63.7.
  - **Rule fixed before the run:** it goes on if the score with correct masks reaches 86.6% and the learned classifier does not
    fall below 78.7%. Then more seeds are proposed. Otherwise it is closed, without variants. One exception: if the pasted patches
    never become more alike than pasted and background (`patch_gap` in the log stays near 0), the loss did not act, and the run
    says nothing about the idea.
  - **Risks:** it may learn to tell two photos apart, or paste edges, and not objects. It could collapse like iBOT's patch
    loss, though here the background patches push against that. We watch the KL.
  - **Problem found by a new test, before the run:** P1's soft edges are not a clean blend. A rim of about 4 pixels around each
    pasted piece is up to 40% greyer than the photo below. All our P1 runs have it, the control too. Without soft edges the rim is almost
    gone and TokenCut was as good (70.5%, first 1,000 practice photos, one seed), so no conclusion changes. We keep it here, so that the
    new loss is the only change; it can make the edge of the piece easier to see for the new loss.
  - **Made exact during the run (epoch 22 of 100), before any score:** "near 0" means a `patch_gap` below 0.05 at the last epoch. So far
    it rose to 0.19 at epoch 10 and fell to 0.11 at epoch 22; the KL follows the control's (0.55 against 0.50).
- **Where the learned classifier's boxes fail** (P1, seeds 0 / 1 / 2, practice photos, share of all photos): too big, but covering the animal, 15.2 /
  13.9 / 7.9%; too small 0.8 / 2.7 / 7.6%; elsewhere 2.6 / 3.7 / 6.4%. So it mostly finds the animal and gets its extent wrong. With the
  right area for each box but its own centre and shape (needs the correct boxes, only a diagnostic): 86.7 / 86.4 / 84.9%. Making all boxes
  10% smaller helps seed 0 (84.6) and hurts seed 2 (76.2), so one factor for all is no solution.
- **Two checks without training, asked by Viet to keep looking for ideas** (P100, three seeds of P1 and of our DINO, and the official DINO):
  - **1. Snap the masks to the photo's colour edges** (`scripts/refine_boxes.py`), with the bilateral solver and values of TokenCut's code.
    - Why: a box depends on its outermost patches, and colour edges tell something that the patches' keys do not use. It raised
      TokenCut's mask IoU by 5 to 13 points (arXiv 2202.11539, tables with DUTS, ECSSD, DUT-OMRON) and FOUND's by 1 to 2 (arXiv
      2212.07834). What it does to boxes is not reported there.
    - Control: the usual boxes, all made smaller by one factor to the same median area.
    - Rule: it goes on if, for the mean of P1's three seeds with the learned classifier, the hard photos gain at least 3 points, CorLoc does not
      fall, and both CorLoc and IoU 0.7 are above the control. All networks then get it.
  - **2. Is the animal in the features, but hidden from a linear classifier?** (`scripts/probe_context.py`, correct masks, a
    diagnostic.) "The features must improve" rests on a classifier that sees one patch at a time.
    - A small convolutional network that also sees the patches around it replaces it. It could learn to find animals by itself, so untrained
      features are the control.
    - P1 at 90% or more, and at least 10 points above untrained features: the information is there, and work goes to a better reader and better
      masks without labels. P1 below 88%: the features are the limit, confirmed. In between, or untrained features within 10
      points: undecided.
  - Cost: about 2 hours of P100 each. No test photos.
- **Result of check 2** (practice photos, correct masks, a diagnostic; CorLoc / hard / IoU 0.7; mean of three seeds for P1 and our DINO):

  | | linear | with the patches around |
  |---|---|---|
  | P1 | 88.8 / 61.6 / 67.0 | 91.9 / 81.1 / 73.9 |
  | our DINO | 82.5 / 48.7 / 57.5 | 90.5 / 79.5 / 71.4 |
  | untrained | 16.7 / 17.5 / 7.7 | 83.0 / 71.3 / 55.0 |
  | official DINO | 97.6 / 92.2 / 91.0 | 94.3 / 90.9 / 82.1 |

  - **Undecided by the rule:** P1 is above 90%, but only 8.9 points above untrained features, not 10. With 1,836 photos with correct
    masks the small network learns much by itself. It also brings all networks close together, and makes the official DINO worse, so it is a
    poor measure of the features. We do not use it to compare networks.
  - **Correction: "at most about 86%" was too low for reading P1.** The linear classifier here uses all patches (`probe_boxes.py`: 32 per photo)
    and is fitted differently, and gets 88.8%. So how the classifier is fitted matters by about 3 points. The rules of the two running trainings use
    `probe_boxes.py` for both sides of the comparison, so they stay as they are.
  - What it says about the goal: the learned classifier without labels gets 79.7%, 9 points below the same kind of classifier with correct
    masks. Better masks to learn from can be worth as much as better features. But training the whole network on its own masks only
    repeated them, so the masks need information from elsewhere; check 1 tests one source.
- **Check 1 is slow** (about 3 seconds of CPU per photo or more). P1's three seeds decide the rule, so it is stopped after them.
- **Problem, check 1 ran 20 times or more too slowly:** each of its 8 workers started 10 threads, and they fought for 10 CPUs. With one
  thread each a photo takes 0.1 instead of 2 seconds. Stopped after an hour, before any score was seen, fixed and started again for all
  networks. The method and the rule did not change.
- **Result of check 1: colour edges fail the rule** (P1, practice photos, seeds 0 / 1 / 2; our DINO and the official DINO still running):

  | | CorLoc | hard | IoU 0.7 |
  |---|---|---|---|
  | learned classifier, as before | 81.4 / 79.7 / 78.0, mean 79.7 | 43.1 / 45.3 / 54.5, mean 47.6 | 54.1 / 53.2 / 51.5, mean 52.9 |
  | snapped to colour edges | 82.6 / 79.8 / 76.0, mean 79.5 | 50.5 / 50.3 / 58.1, mean 53.0 | 57.3 / 55.8 / 53.1, mean 55.4 |
  | control: all boxes smaller | 82.6 / 81.0 / 78.3, mean 80.6 | 45.3 / 48.1 / 56.8, mean 50.1 | 56.5 / 55.4 / 52.8, mean 54.9 |

  - The hard photos gain 5.3 points, more than the 3 asked. But CorLoc falls by 0.2 and is 1.2 below the control. So it does not go on.
  - On the hard photos it beats the control for each seed (by 5.2, 2.2 and 1.3), so colour does tell something about the animal's
    edge there. It costs other photos, most for seed 2, whose boxes were already the smallest.
  - With correct masks it lowers CorLoc too (85.4 to 84.7), so it cannot lift the limit of this reader.
  - No tuning of its values on the practice photos: that would fit them to these photos.
  - **The other networks, for the record** (learned classifier, CorLoc / hard / IoU 0.7): our DINO, mean of three seeds, 62.8 / 44.2 / 37.9 as
    before, 60.5 / 48.5 / 38.5 with colour edges, 63.3 / 47.2 / 38.7 for the control. Official DINO 98.8 / 96.6 / 90.6 as before, 98.9 / 97.3 /
    91.6 with colour edges, 98.8 / 96.5 / 90.2 for the control. The same picture for our DINO as for P1: hard photos gain, the total does not. Closed.
- **Result of P1 with CP2's patch loss: it fails the rule and is closed** (seed 0, 100 epochs, 8.7 hours on a P100; practice photos, CorLoc / hard):

  | | TokenCut | learned classifier | IoU 0.7, learned | correct masks (diagnostic) |
  |---|---|---|---|---|
  | control (pastelarge100t04) | 72.4 / 46.7 | 78.7 / 54.0 | 51.5 | 83.6 / 63.7 |
  | with the patch loss | 73.6 / 46.4 | 81.2 / 49.0 | 55.4 | 83.6 / 63.3 |

  - The rule asked for 86.6% with correct masks; it is 83.6%, the same as the control. The learned classifier passed its part (78.7%).
  - The loss did act: `patch_gap` was 0.137 at the last epoch (limit 0.05), and the KL was 1.48, no collapse. So the run counts.
  - Without labels it gains 2.5 points in total and loses 5.0 on the hard photos. P1's own seeds differ by 3.4 and 11.4
    points there, so one seed shows neither. No variants and no more seeds, as fixed before the run.
  - **Pattern:** at 100 epochs P1 gets 83.6-83.7% with correct masks (`probe_boxes.py`) with 2,367, 4,734 or 9,469 photos, with pasted
    large crops and temperature 0.04, and with this loss. Only 200 epochs gave more (86.1, seed 0). The 400-epoch run tests that next.
- **Result of P1 with 400 epochs: undecided by the rule** (seed 0, 29.2 hours on a P100, KL 0.88, no collapse; practice photos, CorLoc / hard):

  | Epochs | TokenCut | learned classifier | correct masks (diagnostic) | training photos with a usable mask |
  |---|---|---|---|---|
  | 100 | 69.4 / 37.2 | 79.0 / 42.3 | 83.7 / 62.9 | not looked up |
  | 200 | 69.2 / 36.6 | 81.4 / 43.1 | 86.1 / 66.7 | 6,518 |
  | 400 | 58.8 / 30.4 | 79.6 / 46.7 | 87.97 / 75.5 | 4,329 |

  - The rule asked for 88% with correct masks and more than 81.4% without labels. It misses both, the first by 0.03. Not below 87% either,
    so longer training is neither shown nor closed.
  - **The features get better and our masks get worse.** With correct masks the hard photos gain 8.8 points, but TokenCut loses 10 in
    total. The classifier learns from these masks, so it cannot show what the features hold. One seed.
- **Check 3, no training: better features with the better masks we already have.** This is the new reason the rule asks for.
  - **Question:** is it the masks or the features that hold us back without labels? The classifier only needs masks to learn from; they need
    not come from the network it reads.
  - **Test:** `scripts/learn_objects.py --masks paste_s0` on the 400-epoch network: its own features, the masks of the recorded 200-epoch
    P1 with the same seed. No labels, the same photos. It costs two trainings, which would be reported.
  - **Rule:** it goes on if CorLoc reaches 84.4% and the hard photos 49.7%, 3 points above the better of the two networks alone (81.4 and
    46.7). Then seeds 1 and 2 with 400 epochs are proposed. Otherwise closed; no search for the best epoch to take masks from.
  - **Two swaps with the official DINO, only to explain, never a result:** its features with P1's masks (are P1's masks good enough
    to learn from?), and P1's features, 200 and 400 epochs, with its masks (how far do much better masks take P1's features?).
  - Cost: under an hour of P100.
- **Result of check 3: it fails the rule, and it answers the question: the features are the limit** (learned classifier, practice photos,
  CorLoc / hard; only P1 with its own or P1's masks is ours):

  | Features of | own masks | masks of P1, 200 epochs | masks of the official DINO (diagnostic) |
  |---|---|---|---|
  | P1, 200 epochs | 81.4 / 43.1 | the same | 83.4 / 58.1 |
  | P1, 400 epochs | 79.6 / 46.7 | **82.2 / 46.3** | 86.3 / 60.1 |
  | official DINO | 98.8 / 96.6 | 97.0 / 87.2 (diagnostic) | the same |

  - 82.2 / 46.3 against the 84.4 / 49.7 asked. Closed. It is one seed and two trainings, so no milestone either.
  - **P1's masks are good enough to learn from:** they teach the official DINO's features 97.0%. With the official DINO's masks, P1's features
    still get only 83.4 and 86.3%.
  - **Correction:** after check 2 we wrote that better masks can be worth as much as better features. For the total score they are not: much
    better masks give 2 to 4 points over P1's masks. On the hard photos they matter more, 14 to 15 points.
  - So no more work on masks or on reading them alone. What gave better features so far is only longer training (correct masks: 83.7, 86.1, 87.97).
- **Search after check 3: how do others get good features from few photos?** Read in the papers:
  - **El-Nouby et al.** (arXiv 2112.10740, Table 1) train with 1% of ImageNet, about 12,800 photos, close to our 9,469, but for 30,000 epochs, to keep
    the number of steps of 300 epochs on all of ImageNet. We stop at 400. Transfer to iNaturalist 2019, DINO against BEiT (learns by filling in
    hidden patches): 70.1 against 74.1 with 1%, 78.4 against 75.2 with all photos. So DINO suffers more from few photos. They also see a slight
    overfitting with very long training. No result for finding objects with frozen features found in the part read.
  - **Convolutional start** (arXiv 2106.14881): helps most in short training, but no self-supervised result and none below ImageNet-1k in the part
    read. MoCo v3 (arXiv 2104.02057) froze the first layer for stability instead. This lowers its priority.
- **Speed test, not a training run** (4 P100s, total batch 64, photo loading not included): 1.31 minutes per epoch with bfloat16, 0.95 with
  fp16, 0.96 in full precision. We use bfloat16, which a P100 does not support natively. The one-GPU test, which also measures photo loading, still waits in the queue.
- **1,600 epochs of P1: we advise against it, not run.** About 102 P100-hours for one seed if photo loading keeps up. The score with correct
  masks rises (83.7, 86.1, 87.97), but the score without labels does not follow (79.0, 81.4, 79.6), and even with the official DINO's masks
  the 400-epoch network gets 86.3.
- **Search: would restoring hidden pixels give better features?** Not a new lead: task 14 cites the same El-Nouby paper as the reason for
  iBOT's patch loss, which failed in task 15 (the patches of a photo became alike). The new point is only the target: pixels are fixed, so
  teacher and student cannot agree on something trivial. Read in the papers:
  - **Restoring pixels alone: closed.** Engstler et al. (arXiv 2311.14665, Table 1, VOC, recall of masks grouped from frozen features):
    with one object per class in the photo DINO gets 38.3 and MAE 31.7; with two, 9.9 and 18.1. Our photos have one animal, the case where DINO is better.
    Vanyan et al. (arXiv 2401.00463) also find MAE's frozen patches poor for nearest neighbors, until 200 high-variance features are removed.
  - **Together with a loss on whole photos: open.** Park et al. (arXiv 2305.00729, Table G.1): SimMIM and MoCo together get 42.2 mIoU
    on ADE20K, SimMIM alone 35.4, MoCo alone 39.7. This is with ImageNet pre-training and MoCo, not few photos and DINO, and it
    is not a test of finding objects with frozen features.
  - **Decision:** no training yet. A run would need a written plan and approval first.
- **Dropped by Viet: P1 with 1,600 epochs.** We cancelled our one-GPU speed test, still waiting after four days: it was only needed for that run.
- **Plan, waiting for approval: P1 with pixel restoring** (one run, seed 0, 100 epochs, name pastepixels100).
  - **Question:** does a second task with a fixed target give features in which the animal is easier to find, when we have only 9,469 photos?
  - **Why it could help:** DINO's loss only acts through the class token, and with few photos that token can be satisfied without good
    patches. Restoring pixels trains every patch. Pixels are fixed, so there is no agreement on something trivial, which is
    what we saw with iBOT's loss. In Park et al. both losses together beat each one alone, but with 1.28 million photos and MoCo.
  - **Method:** P1 stays exactly as it is. In addition the student sees one large crop per photo again, the one that is rarely blurred, not
    pasted, with 60% of it hidden in blocks of 32 x 32 pixels. One linear layer on its last block's patches gives the
    pixels, and the loss is the average absolute error on the hidden part. These are SimMIM's settings (arXiv 2111.09886). The
    teacher, the crops and the DINO loss do not change. Only the student's ViT is shared, the linear layer is thrown away after training.
  - **Weight:** loss = DINO + 4 x pixels, the ratio 0.8 to 0.2 that Park et al. analyse. It is borrowed, not tuned.
  - **Control:** paste100 (seed 0, same epochs): TokenCut 69.4 / 37.2, learned classifier 79.0 / 42.3, correct masks 83.7 / 62.9.
  - **Rule:** it goes on if the score with correct masks reaches 86.7% (3 points more) and the learned classifier does not fall
    below 79.0%. Then seeds 1 and 2 are proposed. Otherwise closed, with no other weights, masks or layers.
  - **Did it act?** The pixel loss must end at least 10% below that of painting the hidden part in the average colour of the
    visible part. If not, the run says nothing about the idea. We also watch the KL for collapse.
  - **Before the run:** a test that the hidden part cannot leak into the input and that only hidden pixels count, and a short run of a few
    minutes for speed and memory, and the size of both losses' gradients. If one is over 10 times the other, we stop and ask.
  - **Risks:** pixels may teach colour and texture, not objects (Park et al. find MIM more texture-oriented), and the last
    block, which we read, gets this loss directly. The control ran on an A100, this would run on a P100. One seed.
  - **Cost:** about 27% more work per step than P1, so about 9 to 10 hours on one P100. P1 with the same extra time (127
    epochs) would gain about 1 point with correct masks, less than the 3 asked.
- **Independent review of this plan: we advise against running it, no training started.** The reviewer read the log and the code, and ran nothing.
  - **Too short to be a fair test:** 100 epochs are about 14,700 steps of 64 photos, less than one epoch of ImageNet. El-Nouby et al. trained
    for 30,000 epochs with a similar number of photos. Failing would close only this recipe at 100 epochs, not the idea.
  - **The weight of 4 does not carry over:** it was for MoCo's loss, which has another scale than DINO's. A short run during the
    warm-up would not show the balance later on.
  - **"Did it act" is too easy:** smoothly continuing nearby colours may already beat the average colour by 10%.
  - **The rule without labels is close to chance:** 79.0 is one seed's score, and P1's seeds differ by 3.4 points.
  - **Corrections:** "P1 stays exactly as it is" is wrong, the new parts would change the random crops. Our target crop has colour changes that
    SimMIM does not use. The cost estimate and the control's numbers were right.
  - The reviewer gives it about 5% to pass the rule. This is a judgement, not a measurement.
- **Approved by Viet: P1 with 400 epochs, seeds 1 and 2** (paste400_s1, paste400_s2). Written before any score of these two exists.
  - **This reopens check 3, which failed its own rule** (82.2 against the 84.4 asked). The report must say so. The rule asked for a clear step forward,
    and that did not come; the new question is only whether the average of three seeds is above 80.
  - **Question:** does our best label-free method reach 80% as the average of three seeds, not only on seed 0?
  - **Method, fixed:** features of the 400-epoch network; the classifier learned from the TokenCut masks of the 200-epoch P1 with the same
    seed (`learn_objects.py --masks paste_s<seed>`). Seed 0 has 82.2 / 46.3. This way of reading was chosen on seed 0 (own masks gave
    79.6), so seeds 1 and 2 are the fair test of it. Own masks are scored too, for the record only, and cannot replace it.
  - **Rule:** practice average of the three seeds at least 80.0%: then an independent audit, and after it the test photos, once. 80-89% is
    recorded only if the test average is at least 80.0% too. Below 80.0% on practice: closed, no test, no other masks, epochs or seeds.
    All three seeds are reported in every case.
  - **What we expect:** seed 0 gained 0.8 over its own 200-epoch score, and the 200-epoch average is 79.7, so about 80.5 on practice. On the
    test photos the 200-epoch method lost 0.6. So passing is close to a coin flip on practice and less likely on test.
  - **Cost:** 29.2 hours each on one P100, about 58 P100-hours. The method then costs 200 + 400 epochs per seed, against 200 for
    the recorded one. It would not lead to 90%.
  - **Same recipe as seed 0:** the code changed since (CP2's loss), but with these options only the logging differs.
- **Result on the practice photos: the rule passes, 81.1%** (rule: 80.0%). Both trainings ended normally (29.2 hours each, last KL 0.89
  and 0.90). Written before the audit and before any test photo was scored.

  | P1, practice photos, seeds 0 / 1 / 2 | CorLoc | mean | hard | mean |
  |---|---|---|---|---|
  | **400 epochs, masks of the 200-epoch network (the fixed method)** | 82.2 / 80.5 / 80.6 | **81.1** | 46.3 / 50.5 / 58.0 | **51.6** |
  | 400 epochs, own masks (for the record) | 79.6 / 78.0 / 81.9 | 79.8 | 46.7 / 42.7 / 52.4 | 47.3 |
  | 200 epochs, own masks (recorded in the 70-79% range) | 81.4 / 79.7 / 78.0 | 79.7 | 43.1 / 45.3 / 54.5 | 47.6 |
  | 400 epochs, TokenCut | 58.8 / 57.0 / 61.2 | 59.0 | 30.4 / 27.9 / 31.5 | 29.9 |
  | 400 epochs, correct masks (diagnostic) | 88.0 / 88.3 / 88.6 | 88.3 | 75.5 / 75.0 / 74.3 | 74.9 |

  - Only seeds 1 and 2 are a fair test of this reading: they average 80.6, against 78.8 for the same seeds with 200 epochs.
  - Against the best fixed box (79.0) the gain is 2.1 points.
  - Using the 200-epoch masks helps seeds 0 and 1 (+2.6, +2.5) but hurts seed 2 (-1.3).
  - **Problems still open:** our milestone rule 5 asks for a baseline with at least as many epochs in total (600), and our longest plain
    DINO has 240. The classifier is still not saved, although we promised it after the last audit.
- **Next:** independent audit, then the test photos once.
- **Independent audit of the 400-epoch method: accepted with conditions.** The reviewer recomputed all scores from the raw boxes and found no
  leak and no bug. Rule written before the scores, right masks and right networks: confirmed. Each scoring job ran once.
  - **No advantage at equal cost (we had missed this):** three 200-epoch P1 networks read together also cost 600 epochs and get 81.2 / 49.8 /
    55.3 (CorLoc / hard / IoU 0.7); one 200-epoch network read at several sizes gets 80.8 / 49.8 / 55.6 with a third of the epochs. This
    method gets 81.1 / 51.6 / 53.9.
  - **Small and not sure over seeds:** +1.4 over the 200-epoch method (95% over photos 0.7 to 2.1; over the three seeds ±2.5), +2.1 over the
    fixed box (0.9 to 3.4; ±2.4). The mean itself is 81.1 ± 2.4 over seeds.
  - **It depends on the 20% edge rule,** chosen with practice masks: 73.3 without it, below the fixed box.
  - Worse than the fixed box for cats (-3.1). Best sign that longer training helps: hard photos +4.0, all three seeds up.
  - More settings chosen with practice labels: 400 epochs, and taking the masks from the 200-epoch network.
  - **Cannot be recorded yet:** rule 5 (no baseline with 600 epochs) and rule 8 (20-NN, VOC07, attention mask) are open.
- **Plan for the test photos, written before any of these runs:**
  1. `learn_objects.py` now saves the classifier on the practice run; the test and VOC07 runs load that file. Practice is run again for the
     three seeds and must give 82.2 / 80.5 / 80.6, each within 0.2. If not: stop and explain first.
  2. Rule 8 before the test, so that the single test scoring is not wasted: 20-NN at least 76.4 (our DINO's 81.4 minus 5), and VOC07 with
     the classifier at least our DINO's 39.7 (means of three seeds). If one fails: no test. The attention mask is reported, without a limit.
  3. Then once, in one pass: `learn_objects scratch/paste400_s<seed>/final.pth --masks paste_s<seed> --photos test`, seeds 0, 1, 2. All three are
     reported. No own masks, several sizes or several networks instead. Test mean below 80.0: closed.
  - Cost: 12 short P100 jobs, about 2 hours together, then 3 for the test. No training.
- **The saved classifier reproduces practice exactly** (82.2 / 80.5 / 80.6, all boxes the same), and rule 8 passes, so the test was allowed:

  | 400 epochs, seeds 0 / 1 / 2 | score | mean | limit or comparison |
  |---|---|---|---|
  | 20-NN on Imagenette | 88.6 / 88.1 / 88.2 | 88.3 | at least 76.4; our DINO 81.4, P1 with 200 epochs 79.2 |
  | VOC07, learned classifier | 47.5 / 47.4 / 49.7 | 48.2 | at least 39.7; P1 with 200 epochs 47.0 |
  | VOC07, TokenCut | 33.7 / 34.0 / 36.4 | 34.7 | worse than P1 with 200 epochs, 40.6 |
  | attention mask IoU, practice | 31.5 / 30.9 / 32.2 | 31.5 | P1 with 200 epochs 22.9, our DINO 29.9 |

- **Test photos, scored once: 81.2%, the rule passes** (83.0 / 80.2 / 80.4; rule: 80.0). 95% interval over photos 80.1 to 82.3; over the three seeds ±3.9.

  | test photos, means of 3 seeds | CorLoc | hard | IoU 0.7 | mean IoU | cats / dogs |
  |---|---|---|---|---|---|
  | **400 epochs, this method** | **81.2** | 55.9 | 54.0 | 67.7 | 81.8 / 80.9 |
  | 200 epochs, recorded | 79.1 | 50.5 | 53.4 | 67.0 | 81.1 / 78.1 |
  | our DINO, 200 epochs, same classifier | 63.0 | 44.8 | 38.0 | 56.7 | 59.5 / 64.7 |
  | best fixed box | 76.6 | 0 | | | |
  | this method without the edge rule | 73.1 | 55.8 | 46.0 | | |

  - Against the recorded method +2.1 (over photos 1.4 to 2.8; over seeds ±1.6). Against the fixed box +4.6 (3.2 to 6.0; ±3.9).
  - On practice the same differences were smaller and not sure over seeds, so the gain is likely but small.
  - Every caveat of the audit stays: the edge rule carries it over 80, and three 200-epoch networks together reach the same on practice.
- **Decision:** not recorded yet. Rule 5 asks for a baseline with at least 600 epochs. That is a new training, so it needs Viet's approval.
- **Approved by Viet: plain DINO with 600 epochs, seed 0** (dino600_s0), the baseline that rule 5 asks for. Written before the run.
  - **Question:** is our 81.1% due to pasting, or only to training three times longer than the plain DINO we compared with?
  - **Method:** the same training without pasting, from scratch, on a P100. Boxes with the same learned classifier, in two ways: learned from
    its own masks, and from the masks of our 200-epoch DINO with the same seed (as in our method). **The higher score counts,** to
    favour the baseline. Practice photos only. Seed 0 is plain DINO's best seed with 200 epochs (70.0 on test, mean 63.0).
  - **Rule:** at most 71.1 (10 points below our 81.1): rule 5 is met and the 80-89% entry is recorded, saying that the baseline has one seed.
    Between 71.1 and 81.1: not recorded, ask Viet about seeds 1 and 2. At least 81.1: not recorded, longer training explains the gain.
  - The 10 points are our choice: plain DINO's three seeds differ by 15 points, so one seed cannot settle a small gap.
  - **Cost:** about 44 P100-hours, then 3 short jobs. It cannot raise our own score.
- **Stopped by Viet, no time left.** The 600-epoch plain DINO run was cancelled after 2.8 hours (epoch 38) and was never scored, so it says
  nothing for or against our method. Its last saved state is kept, and the same command would continue it.
- **Where Task 23 ends:** recorded: 79.1% on the test photos (P1 with 200 epochs and the learned classifier). Passed the audit and the test but not
  recorded: 81.2% (P1 with 400 epochs), because no plain DINO was trained as long. The goal of 90% was not reached.
