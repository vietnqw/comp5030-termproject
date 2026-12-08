# COMP5030 Term Project: Re-implementation Topic Research and Plan

Stage: research and planning only. No code or experiments yet.

## 1. What the course asks for (from `project-requirements/`)

- Up to 3 students. The format can be implementation of an existing algorithm, an application, or research.
- Two-page proposal in research-paper style: problem, motivation and objective, method, resources, and how success is evaluated.
- Final deliverables: a report in paper format (problem, approach, experimental results, implementation details), code as a .zip on Canvas, a poster session, and a 15-minute talk plus 5 minutes of Q&A.
- The talk is graded on Problem formulation 20%, Methodology 25%, Data and experimental setup 15%, Results and analysis 20%, and Slides and communication 20%.
- The course lists suggested datasets, including CIFAR, Imagenette, ImageNet, COCO, Oxford-IIIT Pet, Cityscapes and others. Other datasets are allowed, and using part of a dataset is allowed.

What this means for a re-implementation: Results and analysis (20%) and Problem formulation (20%) together carry as much weight as Methodology. Copying an algorithm and reporting one number would score poorly on both. The project needs a **question** that the re-implementation answers, an experimental design with baselines and ablations, and a pipeline that produces clear visuals for the poster.

## 2. Constraints assumed

| Item | Assumption | Status |
|---|---|---|
| Time | About 5 to 6 weeks from proposal to final | **Unconfirmed**: the handout says deadlines come after the midterm |
| Compute | One mid-range GPU per student (Kaggle or Colab T4/P100, or a lab GPU), about 30 GPU-hours per student per week | **Unconfirmed** |
| Team | 3 master's students, comfortable with PyTorch | Given |

## 3. Candidates evaluated

| Candidate | Paper | Academic value | Feasibility on 1 GPU in ~5 weeks | Verdict |
|---|---|---|---|---|
| **DINO** (self-distillation, ViT), with its "emergent segmentation" claim tested by **TokenCut** | Caron et al., ICCV 2021; Wang et al., CVPR 2022 | High. It is a landmark method, and the paper makes a testable scientific claim that attention maps segment objects without labels | Feasible at small scale (Imagenette). ViT training at small scale is the main risk (see §5) | **Recommended** |
| FixMatch (semi-supervised, CIFAR-10) | Sohn et al., NeurIPS 2020 | Medium. It is classification only, and full reproductions already exist (Microsoft USB, 14 SSL algorithms, 3 seeds) | Full schedule is long on one GPU; would need a shortened schedule | Backup. Low novelty, weak visuals for the poster |
| 3D Gaussian Splatting | Kerbl et al., SIGGRAPH 2023 | High, with strong visuals | Official README needs 24 GB VRAM for paper-quality results. Re-implementing the CUDA rasterizer is too much work. With `gsplat` doing the rasterization, the team would only wire up the remaining parts | Too ambitious from scratch, too thin with gsplat |
| CoOp / CoCoOp (prompt learning on CLIP) | Zhou et al., IJCV 2022 / CVPR 2022 | Medium | Very cheap: frozen CLIP, 16 learnable context tokens | Risk of being judged trivial: the core is about 300 lines on top of CLIP |
| TokenCut alone | Wang et al., CVPR 2022 | Medium | Training-free, so cheap | Too thin alone. Used as part of the recommended plan |
| MAE, SimCLR, U-Net, YOLO, ViT from scratch | (well known) | Low to medium as re-implementations | Feasible | Heavily reproduced, with no question to answer |
| DETR | Carion et al., ECCV 2020 | High | Known for very long training schedules (my knowledge, not checked here) | Too heavy |

## 4. Recommended direction

**Title (working):** *Do DINO's emergent object masks survive at small scale? A from-scratch re-implementation of DINO and TokenCut*

### Why this direction

- **A falsifiable claim to test.** DINO's headline claim is that self-supervised ViTs learn attention maps that segment objects, while supervised ViTs do not. On PASCAL VOC12, ViT-S/16 attention-mask Jaccard is 45.9 for DINO versus 27.3 for supervised training (DINO paper, Appendix D). All of that was measured with ImageNet-scale training on 16 GPUs. Whether the property appears when DINO is trained on ~9.5k images on one GPU is an open, practical question. A positive or a negative answer can both be reported with analysis.
- **The paper's own ablations give a checklist of what to reproduce.** The paper shows collapse without the momentum teacher (0.1 linear accuracy), with teacher temperature at 0.08 (0.1 k-NN), and with center momentum at 0.999 (0.1 k-NN). Multi-crop adds +3.4 linear accuracy. These are concrete results to reproduce at small scale.
- **There are reproduction anchors, so correctness can be checked.**
  1. Our TokenCut code running on the **official** DINO ViT-S/16 weights must match the published CorLoc of 68.8 on VOC07 (TokenCut README).
  2. Our DINO training code must match the **official DINO repo** run on the same small-scale configuration.
- **Course fit.** Imagenette and Oxford-IIIT Pet are both on the course dataset list. The work covers transformers, self-supervision, segmentation and localisation, and the outputs (attention maps, masks, boxes) are visual.
- **Prior evidence that small-scale is plausible.** Gani et al. (BMVC 2022, *How to Train Vision Transformer on Small-scale Datasets?*) use self-distillation on low-resolution views to pre-train ViTs on small datasets such as CIFAR and Tiny-ImageNet, with public code.

### Research questions

- **RQ1 (reproduction):** Can DINO, implemented from the paper, train a ViT-S on Imagenette without collapse, and how close does it come to the official code under the same budget?
- **RQ2 (emergent property):** At this scale, do DINO attention maps segment objects better than a supervised ViT trained on the same data? Measured as Jaccard on Oxford Pet masks and CorLoc.
- **RQ3 (ablation):** Which DINO components (momentum teacher, centering, sharpening, multi-crop) does the emergent property depend on, and does it track k-NN accuracy across runs?

## 5. Scope and architecture

```
Imagenette train (9,469 imgs)
      │  multi-crop: 2 global + 6 local views
      ▼
 student ViT-S/16 ──► DINO head (MLP, bottleneck 256, K prototypes) ──► softmax(T_s = 0.1)
 teacher ViT-S/16 (EMA of student, λ 0.996 → 1) ──► head ──► centre, softmax(T_t 0.04 → 0.07)
      │                 loss = cross-entropy(teacher(global), student(all other views))
      ▼
 frozen backbone ──► k-NN / linear probe (Imagenette val, 3,925 imgs)
                 ──► [CLS] attention, last layer ──► threshold (keep 60% of mass) ──► mask ──► Jaccard vs Pet trimap
                 ──► last-layer keys ──► TokenCut (graph of patches, Normalized Cut) ──► box ──► CorLoc
```

**What the team implements from scratch:** the multi-crop augmentation, the DINO head, the loss with centering and sharpening, the EMA teacher, the cosine schedules (learning rate, weight decay, momentum, teacher temperature), the k-NN evaluator, attention-mask extraction, TokenCut (patch affinity graph, generalized eigenproblem, seed and connected-component box), and the metrics.

**What the team reuses:** the ViT backbone (`timm`) and the official DINO weights, which serve only as an upper bound and as the TokenCut anchor.

**Defaults** (from the paper and official `main_dino.py`):
- AdamW, learning rate 5e-4 × batch/256, warm-up 10 epochs
- Weight decay 0.04 → 0.4
- Student temperature 0.1, teacher temperature warm-up 0.04 → 0.07 over 30 epochs
- Center momentum 0.9
- Gradient clipping 3.0, last layer frozen for epoch 1
- Global crop scale (0.4, 1), local crop scale (0.05, 0.4)

**Small-scale changes** (ours, to be tuned):
- K = 4,096–8,192 instead of 65,536.
- Batch size 64–128 with fp16.
- Global crops at 224 px, or 160 px if compute is short.
- 100–300 epochs on Imagenette.

**Risk and fallback.** solo-learn reports that DINO with ViT-Tiny on ImageNet-100 reaches only 63.0% at 400 epochs, and its README calls ViT training "very compute intensive and unstable", needing fp32 at batch 128. The fallback ladder, in order:
1. Use low-resolution global and local views as in Gani et al.
2. Use ViT-Tiny instead of ViT-S.
3. Fall back to ImageNet-100 or Imagenette at 160 px.

The evaluation half (RQ2) never blocks, because it runs on the official weights from day one.

**Out of scope:** ImageNet-scale training, DAVIS video segmentation, the trained second-stage detector (TokenCut+CAD), and the bilateral-solver mask refinement.

## 6. Datasets

| Dataset | Use | Size / labels |
|---|---|---|
| Imagenette (fast.ai) | DINO pre-training (train split), k-NN and linear probe (val split) | 10 ImageNet classes; 9,469 train / 3,925 val |
| Oxford-IIIT Pet | Attention-mask Jaccard against trimap foreground; CorLoc against a box derived from the trimap | 37 breeds, about 200 images each, pixel trimaps, CC BY-SA 4.0 |
| PASCAL VOC07 trainval | TokenCut anchor with official weights (target CorLoc 68.8) | Standard object-discovery benchmark |
| (optional) ECSSD | Saliency check (TokenCut ViT-S/16 published: maxF 80.3, IoU 71.2) | Only if time allows |

Imagenette's classes and Pet's cats and dogs do not overlap, so Pet tests transfer of the emergent property to unseen objects. This is a design choice the report should state.

## 7. Evaluation and key experiments

**Metrics:**
- k-NN top-1 (k = 20, cosine, temperature-weighted as in DINO) and linear-probe top-1 on Imagenette val.
- Jaccard (IoU) of the thresholded [CLS] attention mask against the Pet trimap foreground: best head and mean over heads.
- CorLoc: a predicted box is correct if IoU > 0.5 with a ground-truth box. This is the usual definition; confirm it against the LOST/TokenCut evaluation code.
- Collapse diagnostics per epoch: teacher output entropy and the KL divergence between teacher and student.

**Runs:**

| # | Experiment | Answers | Approx. GPU-h (T4, my estimate) |
|---|---|---|---|
| E0 | TokenCut + attention Jaccard on **official** DINO ViT-S/16 (VOC07, Pet) | Anchor: our evaluation code is correct | < 2 |
| E1 | Our DINO, ViT-S/16, Imagenette, main config, about 200 epochs | RQ1 | 12–15 |
| E2 | Official DINO repo, same config and seed | RQ1: implementation parity | 12–15 |
| E3 | Supervised ViT-S/16 on Imagenette, same budget | RQ2 baseline (paper: supervised attention is worse) | 4–6 |
| E4 | Random-init ViT (floor) | RQ2 floor (paper: random 22.0 Jaccard on VOC12) | 0 |
| E5–E9 | Ablations at 100 epochs: no momentum teacher; no centering; teacher temperature 0.08; no multi-crop; center momentum 0.999 | RQ3 (expect collapse in several, as in the paper) | 5–7 each |
| E10 | Scatter of k-NN accuracy against Jaccard and CorLoc across all runs | RQ3: does segmentation quality follow classification quality? | 0 |

How the compute estimate was made: the official README reports a vanilla ViT-S 100-epoch ImageNet run at "1.75 day" on 8 GPUs, which is about 2.6 GPU-hours per million images. Imagenette for 200 epochs is about 1.9 M images, and a T4 is roughly 2–3× slower than the paper's GPUs. **These figures are an extrapolation, not measured.** Week 1 must time a short run. The total of about 80–100 GPU-hours fits 3 students × ~30 h/week if the long runs start by week 2.

**Results to show on the poster:**
- A table of k-NN / linear / Jaccard / CorLoc rows: official upper bound, ours, official code at small scale, supervised, random, and each ablation.
- An attention-map grid comparing DINO with the supervised model on Pet.
- TokenCut box examples.
- Collapse curves (entropy over epochs).
- The E10 scatter plot.

## 8. Division of work

| Student | Owns | Also |
|---|---|---|
| **A: Training** | DINO training code: multi-crop, head, loss, EMA, schedules, fp16. Runs E1, E2 and the ablations | Methodology section and slides |
| **B: Representation evaluation** | k-NN and linear probe, supervised ViT baseline (E3), attention-mask extraction, Pet Jaccard, collapse diagnostics | Data and experimental-setup section |
| **C: Object discovery** | TokenCut re-implementation, CorLoc, VOC07 anchor (E0), Pet boxes, visualisation scripts, poster figures | Results and analysis section, poster layout |

Everyone shares the ablation runs (compute is spread across 3 accounts), the proposal, the final report, and the statement of each member's contributions, which the talk requires.

## 9. Milestones (6 weeks; compress once the real deadline is known)

| Week | Milestone | Exit check |
|---|---|---|
| 1 | Two-page proposal. Data downloaded. Official weights loaded. Timed 5-epoch DINO run | Proposal submitted; GPU-hour estimate replaced by a measured one |
| 2 | **E0 passes**: our TokenCut gets about 68.8 CorLoc on VOC07 with official weights. DINO code runs end to end without collapse for 20 epochs | Anchor within ±1–2 points, or a documented reason it differs |
| 3 | E1 and E2 started; E3 done. Pet Jaccard pipeline done | Evaluation runs on any checkpoint with one command |
| 4 | E1 and E2 finished; parity analysis. Ablations E5–E9 running | RQ1 answered |
| 5 | Ablations finished; E10; figures | RQ2 and RQ3 answered |
| 6 | Report, poster, slides, code .zip | Rehearsed 15-minute talk |

Decision points:
- End of week 2: if the DINO ViT-S run is unstable, move down the fallback ladder in §5.
- End of week 4: if E1 and E2 differ a lot, the parity analysis itself becomes the RQ1 result.

## 10. Main risks

1. **ViT training instability at small scale** (solo-learn's warning). Mitigation: the fallback ladder, plus fp32 if fp16 diverges.
2. **The emergent property may not appear at this scale.** This is still a valid answer to RQ2. Report it with the supervised and random baselines and the E10 analysis.
3. **The compute estimate is extrapolated.** Measure it in week 1 and cut epochs or the number of ablations, not the baselines.
4. **"Just a re-implementation" critique.** Answered by the research questions, the two reproduction anchors, and the ablation-to-property analysis.

## Sources

- DINO paper: https://arxiv.org/abs/2104.14294 (HTML: https://arxiv.org/html/2104.14294v2). Appendices B, D and E were read verbatim. Main-text Tables 5, 7 and 8 (DAVIS, component table, compute) were **not** verified, so their numbers are not used above.
- DINO code and weights: https://github.com/facebookresearch/dino (archived, read-only). Defaults are from `main_dino.py`.
- TokenCut: https://arxiv.org/abs/2202.11539, https://github.com/YangtaoWANG95/TokenCut (CorLoc ViT-S/16: VOC07 68.8, VOC12 72.1, COCO20k 58.8)
- LOST: https://arxiv.org/abs/2109.14279, https://github.com/valeoai/LOST (ViT-S/16: 61.9 / 64.0 / 50.7)
- solo-learn small-scale results: https://github.com/vturrisi/solo-learn
- Gani et al., BMVC 2022: https://arxiv.org/abs/2210.07240, code https://github.com/hananshafi/vits-for-small-scale-datasets
- Imagenette: https://github.com/fastai/imagenette; split counts: https://huggingface.co/datasets/frgfm/imagenette
- Oxford-IIIT Pet: https://www.robots.ox.ac.uk/~vgg/data/pets/
- Alternatives: FixMatch https://arxiv.org/abs/2001.07685, USB https://github.com/microsoft/Semi-supervised-learning; 3DGS https://github.com/graphdeco-inria/gaussian-splatting, gsplat https://github.com/nerfstudio-project/gsplat; CoOp https://arxiv.org/abs/2109.01134, CoCoOp https://arxiv.org/abs/2203.05557
