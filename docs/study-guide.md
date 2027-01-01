# Study guide

What you must be able to explain without notes. The report has the details.

## The story in five sentences
1. DINO learns from photos without labels, and the official one can find objects, but it saw 1.3 million photos.
2. We trained it on 9,469 photos: it learns categories (81.4%) but does not find the animal (48.8%, worse than a box around the whole photo, 53.4%).
3. The reason: crops of one photo share their background, so matching backgrounds is enough, and the network never needs the object.
4. We paste half of the small crops on another photo and keep the target, so the background no longer helps: 68.8%, better in all 3 seeds.
5. Two controls show that it needs both the other photo and the one-photo target.

## Ideas to know, and where the code is
| Idea | In one sentence | Code |
|---|---|---|
| ViT-S/16 | the photo is cut into 16 x 16 patches; the class token describes the whole photo | `src/models.py` |
| Student and teacher | the student copies the teacher's output for other crops; the teacher is a slow average of the student | `src/dino.py`: `Loss`, `update_teacher` |
| Collapse | giving the same output for every photo would also solve the task | `src/dino.py`: `Loss` |
| Centering and sharpening | subtracting the mean output stops one output from winning; a low temperature stops a flat output; together they prevent collapse | `src/dino.py`: `Loss` |
| TokenCut | connect similar patches, cut the photo where the connections are weakest, take the group with the most extreme patch | `src/tokencut.py`: `tokencut` |
| Pasting | shrink a crop, paste it on the crop of another photo, keep the target | `src/dino.py`: `paste_on_others` |
| CorLoc | share of photos whose box has an IoU of at least 0.5 with the correct box | `scripts/evaluate.py`: `box_iou` |
| 20-NN | the 20 most similar training photos vote for the category | `scripts/evaluate.py`: `vote` |

## Likely questions
**Your method loses to a fixed box. Is it useful?**
At IoU 0.5 it does lose, 68.8 against 76.6, because pets are mostly large and near the middle. The fixed box was also chosen with correct boxes, and we use none for training. At the stricter 0.7
we win, 44.8 against 37.4, and where the fixed box fails we find 42.2% against 22.1% for plain DINO. The claim is that pasting improves DINO,
not that the problem is solved.

**How do you know it is the background?**
We compared each photo's description with that of the animal alone and the background alone. Ours is closer to the background (-0.26), the official one to the
animal (+0.61), and pasting moves ours to about 0. This fits the explanation but does not prove it. The stronger evidence is the controls.

**Why does the mixed target fail?**
If the target describes both photos, the student can describe everything it sees. With the target of one photo, it must work out which part belongs to it.

**Is the gain just luck?**
Three seeds each, and the worst with pasting (66.3) is far above the best without (52.8). It also holds on VOC07: 40.6 against 30.3.

**Is it only because pasting trains longer?**
It takes 7% more time. In an earlier check, plain DINO with 20% more epochs gained at most 2.7 points (that run is on the `improve` branch).

**Did you tune on the test photos?**
No. Choices were made on the practice photos. At the end we scored the same networks on the test photos again with the final code, and the scores did not change.

**Is pasting new?**
No. Others paste too, but they cut out the object, tell the network where it is, or mix the target. Our contribution is the small-data test, the diagnosis and the
controls.

**Why is the attention mask worse?**
We do not know. It also happens in the two controls that do not improve the boxes, so it is a side effect of pasting. TokenCut reads the patch features, not this attention.

**Why Imagenette for training and pets for testing?**
To see whether the network learned what an object is, not whether it remembers its training categories. Imagenette has one dog category and no cats, and we do
as well on cats (71.9%) as on dogs (67.2%).

**Why did you not train on more photos?**
The question is what is possible with little data. More photos is the obvious next step.

**What would you do next?**
More photos, three seeds for the controls, and finding out why the attention gets worse.

## Numbers to remember
48.8 → **68.8** (test) · 53.4 whole photo · 76.6 fixed box · 95.8 official · controls 49.0 (grey) and 47.2 (mixed) against 69.4 (practice)

## Talk, 15 minutes
| Part | Minutes | Show |
|---|---|---|
| Problem: boxes are expensive; does DINO still find objects with little data? | 3 | one photo with its box |
| Method: DINO, TokenCut, pasting | 5 | figure 1 |
| Data and setup | 2 | the table of photos, the simple guesses |
| Results: it fails, why, the fix, the controls | 4 | figures 2, 3 and 5 |
| Limits, conclusion, contributions | 1 | the fixed box, next steps |
