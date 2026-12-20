# References for the improvement work

Each title and arXiv ID was checked on its arXiv page on 20 Dec 2026. Venues marked "(venue not checked)" are not
stated on the arXiv page. Quote a claim in the report only after reading it in the paper.

| Paper | arXiv | What we use it for |
|---|---|---|
| Caron et al., Emerging Properties in Self-Supervised Vision Transformers (DINO), ICCV 2021 (venue not checked) | [2104.14294](https://arxiv.org/abs/2104.14294) | the method we train |
| Wang et al., Self-Supervised Transformers for Unsupervised Object Discovery using Normalized Cut (TokenCut), CVPR 2022 | [2202.11539](https://arxiv.org/abs/2202.11539) | the box; 68.8 CorLoc on VOC07 is in its Table 1 |
| Siméoni et al., Localizing Objects with Self-Supervised Transformers and no Labels (LOST), BMVC 2021 | [2109.14279](https://arxiv.org/abs/2109.14279) | related object discovery method |
| Zhou et al., iBOT: Image BERT Pre-Training with Online Tokenizer, ICLR 2022 (venue not checked) | [2111.07832](https://arxiv.org/abs/2111.07832) | the patch loss of task 15; settings checked in its code |
| El-Nouby et al., Are Large-scale Datasets Necessary for Self-Supervised Pre-training? | [2112.10740](https://arxiv.org/abs/2112.10740) | restoring hidden parts is "more robust to the type and size of the pre-training data than popular self-supervised methods trained by comparing image embeddings" (abstract) |
| Konstantakos et al., Self-Supervised Visual Learning in the Low-Data Regime: A Comparative Evaluation, Neurocomputing | [2404.17202](https://arxiv.org/abs/2404.17202) | low data means 50k to 300k images there |
| Liu et al., Efficient Training of Visual Transformers with Small Datasets, NeurIPS 2021 | [2106.03746](https://arxiv.org/abs/2106.03746) | another loss for small data (not tried) |
| Lee et al., Vision Transformer for Small-Size Datasets | [2112.13492](https://arxiv.org/abs/2112.13492) | architecture changes for small data (not tried) |
| Li et al., Locality Guidance for Improving Vision Transformers on Tiny Datasets (venue not checked) | [2207.10026](https://arxiv.org/abs/2207.10026) | (not tried) |
| Gani et al., How to Train Vision Transformer on Small-scale Datasets?, BMVC 2022 | [2210.07240](https://arxiv.org/abs/2210.07240) | self-supervised training on the small dataset itself |
| Cao and Wu, Rethinking Self-Supervised Learning: Small is Beautiful | [2103.13559](https://arxiv.org/abs/2103.13559) | self-supervised learning on small data |
| Yun et al., Patch-level Representation Learning for Self-supervised Vision Transformers (SelfPatch), CVPR 2022 | [2206.07990](https://arxiv.org/abs/2206.07990) | another patch loss (not tried) |
| Ziegler and Asano, Self-Supervised Learning of Object Parts for Semantic Segmentation (Leopart), CVPR 2022 | [2204.13101](https://arxiv.org/abs/2204.13101) | needs a trained DINO, so not for us |
| Stegmüller et al., CrOC: Cross-View Online Clustering for Dense Visual Representation Learning, CVPR 2023 | [2303.13245](https://arxiv.org/abs/2303.13245) | (not tried) |
| Darcet et al., Vision Transformers Need Registers, ICLR 2024 (venue not checked) | [2309.16588](https://arxiv.org/abs/2309.16588) | artifact tokens; in DINOv2 "only the three largest models exhibit outliers", but OpenCLIP and DeiT-III show them at base size |
