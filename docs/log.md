# Log

What we did in each task of [plan.md](plan.md), how we checked it, what went wrong and what we decided.

## Phase 1: Write the code and check it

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
- **Did:** TokenCut takes the network's description of each patch, splits the patches into object and background
  (`tokencut` in `src/tokencut.py`), and draws a box around the object patches (`patches_to_box`). It needs no
  training. `scripts/evaluate.py` runs it on every photo (`find_object`) and scores the boxes (`box_iou`,
  `score_objects`). Tests: `tests/test_tokencut.py`, `tests/test_evaluate.py`.
- **How it is scored: CorLoc,** the % of photos where the predicted box is right. A box is right if it overlaps the
  correct box well: the area they share is at least half of the area they cover together (IoU ≥ 0.5). On VOC07 the
  correct boxes come with the dataset; on Oxford-IIIT Pet we make them from the masks (task 1).
- **Checked:** we repeated the TokenCut paper's own experiment, the official DINO network on the 5,011 VOC07 photos.
  We get **68.6%** and the paper reports 68.8%, so our TokenCut works like the authors'.

### Task 3: Find the object with the attention mask (Tuan)
- **Did:** a second way to find the object, which gives the animal's shape instead of a box. The network's last layer
  has 6 attention heads, and each one shows how much the network looks at each patch. We average the 6 heads and keep
  the most-looked-at patches that together hold 60% of the attention (`attention_mask` in `src/tokencut.py`), and
  turn these patches into a pixel mask (`patches_to_pixels`). `scripts/evaluate.py` scores the mask (`mask_iou`) and
  also scores a box around the whole photo as a simple guess (in `score_objects`).
- **How it is scored: mask IoU,** how much our mask and the Oxford-IIIT Pet mask overlap: the area they share divided
  by the area they cover together, from 0% (no overlap) to 100% (the same). Pixels on the uncertain edge of the animal
  are not counted.
- **Checked:** first scores on the 3,673 Oxford-IIIT Pet practice photos, for the two networks that need no training
  by us:

  | | CorLoc (TokenCut box) | cats | dogs | Mask IoU (attention mask) |
  |---|---|---|---|---|
  | official DINO | 96.0% | 93.4% | 97.2% | 55.7% |
  | untrained | 42.1% | 43.0% | 41.6% | 29.9% |
  | box around the whole photo | 54.2% | - | - | - |

  The official DINO is far ahead of the untrained network, so both scores really measure how well a network finds the
  animal. The box around the whole photo beats the untrained network, because in many photos the animal fills most of
  the photo. Our DINO must beat 54.2% to show that it learned to find objects.

### Task 4: DINO training (Phat)
- **Did:** our own code for DINO training. DINO cuts each photo into several crops: 2 large crops, which cover most of
  the photo, and some small crops, which cover a small part of it. Two copies of the network, a student and a
  teacher, describe the crops. The student learns to give, for every crop, the same output that the teacher gives for
  the large crops of the same photo. The teacher is not trained directly: after each step it moves slightly toward the
  student. No labels are needed. The parts (crops, head, loss, teacher update, schedules) are in `src/dino.py`, the
  training run is `scripts/train_dino.py`, and `scripts/check_dino.py` compares our code with the authors' code.
  Tests: `tests/test_dino.py`.
- **Checked:**
  - **It matches the DINO authors' public code.** We gave the same inputs to our code and to theirs. Both give the same
    loss, the same network outputs and the same training schedules (learning rate and others), up to rounding error.
  - **It does not collapse.** DINO can fail by "collapsing": the network gives the same output for every photo, and
    then learns nothing. We watch the difference between the teacher's and the student's outputs (the KL value),
    which drops to 0 when this happens. In a 20-epoch test run (an epoch is one pass over the 9,469 Imagenette
    training photos) it went from 0.78 to 0.28, so the network was still learning. The run took 14 minutes on one GPU.
  - **After 20 epochs it is not yet better than the untrained network:** on the Oxford-IIIT Pet practice photos it gets
    CorLoc 43.3% (untrained: 42.1%) and mask IoU 27.9% (untrained: 29.9%). This is expected so early; the full runs in
    phase 2 are 200 epochs.
- **Decisions:** we have one GPU instead of the paper's 16, so some settings differ from the DINO paper:
  - 64 photos per training step (paper: 1,024);
  - 6 small crops per photo (paper: 10 in its best network, 6 in most of its experiments);
  - 200 epochs, which take about 2.3 hours (20 epochs took 14 minutes).

### Task 5: Supervised training, and the category test (Viet)
- **Did:** the supervised network, which learns to name the category of each Imagenette photo from its label
  (`scripts/train_supervised.py`). And a category test, which shows whether a network has learned what is in a photo
  (`vote` and `score_categories` in `scripts/evaluate.py`). It prepares every photo the same way for all networks
  (`CENTER_CROP` in `src/data.py`). Tests: `tests/test_evaluate.py`.
- **How it is scored: 20-NN.** The network describes every Imagenette photo with a list of numbers. Each validation
  photo is given the category that most of its 20 most similar training photos have. The score is the % of validation
  photos that get their true category. Guessing gives 10%, because there are 10 categories.
- **Checked:**
  - **The test works:** the official DINO gets 99.1% and the untrained network 31.5%.
  - **The supervised network learns:** after a 20-epoch test run (2 minutes on one GPU) it names the category of 73.2%
    of the validation photos correctly, and gets 72.2% on 20-NN. Our DINO after 20 epochs gets 37.2%.
- **Decisions:** to be fair, the supervised network gets the same GPU time as our DINO, not the same number of epochs.
  One supervised epoch is about 8 times faster than one DINO epoch (in DINO the student describes 8 crops of each
  photo and the teacher 2; the supervised network describes one), so it trains for about 1,700 epochs in the same 2.3 hours.

### Task 6: Progress report (Tuan)
- **Did:** a draft of the progress report, with the results above. No code. The LaTeX draft is in
  `scratch/progress-report/`, which git does not track.
- **Decisions:** two changes from our proposal:
  - **One extra DINO experiment instead of three.** We keep only DINO without the small crops, to see whether they help
    it find objects. The proposal also had DINO without centering (a correction of the teacher's output) and without
    the teacher. The DINO paper already shows that both fail: without centering the network collapses, and without the
    slowly updated teacher it does not learn. So we don't repeat them.
  - **Each network is trained three times**, with different random seeds, using the GPU time saved. Then we can tell a
    real difference between networks from luck.
