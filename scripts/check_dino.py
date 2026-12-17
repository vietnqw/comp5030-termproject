"""Check our DINO code against the authors' public code on the same inputs.

git clone https://github.com/facebookresearch/dino scratch/dino-official
python -m scripts.check_dino
"""
import sys

import torch
import torch.distributed as dist

from src.dino import Head, Loss, cosine

sys.path.insert(0, "scratch/dino-official")
import main_dino  # noqa: E402
import utils  # noqa: E402
from vision_transformer import DINOHead  # noqa: E402

dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29511", rank=0, world_size=1)
torch.manual_seed(0)
K, B, CROPS, EPOCHS, STEPS = 1000, 8, 8, 200, 147


def check(name, ours, theirs):
    ours, theirs = torch.as_tensor(ours).double(), torch.as_tensor(theirs).double()
    difference = (ours - theirs).abs().max().item()
    assert difference < 1e-5, f"{name}: difference {difference}"
    print(f"{name}: same (largest difference {difference:.1e})")


# Head: copy the authors' weights into ours and compare the outputs and gradients.
their_head, our_head = DINOHead(384, K), Head(384, K)
our_head.mlp.load_state_dict(their_head.mlp.state_dict())
our_head.last.weight.data.copy_(their_head.last_layer.weight_v.data)
x = torch.randn(B, 384)
check("head output", our_head(x), their_head(x))
target = torch.randn(B, K)
(our_head(x) * target).sum().backward()
(their_head(x) * target).sum().backward()
check("head gradient", our_head.last.weight.grad, their_head.last_layer.weight_v.grad)

# Loss and center, over several epochs so that the center and the teacher temperature change.
their_loss, our_loss = main_dino.DINOLoss(K, CROPS, 0.04, 0.07, 30, EPOCHS), Loss(K)
for epoch in (0, 1, 15, 29, 30, 199):
    student, teacher = torch.rand(CROPS * B, K) * 2 - 1, torch.rand(2 * B, K) * 2 - 1
    ours, _ = our_loss(student, teacher, 0.04 + 0.03 * min(1, epoch / 29))
    check(f"loss, epoch {epoch}", ours, their_loss(student, teacher, epoch))
    check(f"center, epoch {epoch}", our_loss.center, their_loss.center)

# Schedules.
total, warmup, lr = EPOCHS * STEPS, 10 * STEPS, 0.000125
ours = [lr * s / (warmup - 1) if s < warmup else cosine(lr, 1e-6, (s - warmup) / (total - warmup)) for s in range(total)]
check("learning rate", ours, utils.cosine_scheduler(lr, 1e-6, EPOCHS, STEPS, warmup_epochs=10))
check("weight decay", [cosine(0.04, 0.4, s / total) for s in range(total)], utils.cosine_scheduler(0.04, 0.4, EPOCHS, STEPS))
check("teacher momentum", [cosine(0.996, 1, s / total) for s in range(total)], utils.cosine_scheduler(0.996, 1, EPOCHS, STEPS))
print("ALL THE SAME")
