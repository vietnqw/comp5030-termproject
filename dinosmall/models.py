"""ViT backbone, DINO projection head, multi-crop wrapper, and backbone loading."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_vit(arch="vit_small_patch16_224", drop_path_rate=0.0, pretrained=False, num_classes=0):
    """timm ViT. num_classes=0 makes model(x) return the [CLS] embedding.

    dynamic_img_size lets the same model take 224 px global crops, 96 px local crops
    and full-size images at evaluation (position embeddings are interpolated).
    """
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes,
                             drop_path_rate=drop_path_rate, dynamic_img_size=True)


class WeightNormLinear(nn.Module):
    """Bias-free linear layer with weight = g * v / ||v|| per output row (DINO's last layer).

    g starts at 1. With learn_norm=False g stays 1, which is DINO's norm_last_layer=True.
    """

    def __init__(self, in_dim, out_dim, learn_norm):
        super().__init__()
        self.v = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.trunc_normal_(self.v, std=0.02)
        self.g = nn.Parameter(torch.ones(out_dim, 1), requires_grad=learn_norm)

    def forward(self, x):
        return F.linear(x, self.g * F.normalize(self.v, dim=1))


class DINOHead(nn.Module):
    """3-layer MLP -> L2-normalised bottleneck -> weight-normalised layer with K outputs."""

    def __init__(self, in_dim, out_dim, hidden_dim=2048, bottleneck_dim=256, norm_last_layer=True):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self.last_layer = WeightNormLinear(bottleneck_dim, out_dim, learn_norm=not norm_last_layer)

    def forward(self, x):
        return self.last_layer(F.normalize(self.mlp(x), dim=-1))


class MultiCropWrapper(nn.Module):
    """Runs the backbone once per group of same-size crops, then the head on all of them.

    Input: a list of crop batches, e.g. [global1, global2, local1, ..., local6].
    Output: [n_crops * batch, out_dim], in the same crop order.
    """

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, crops):
        if not isinstance(crops, (list, tuple)):
            crops = [crops]
        feats, start = [], 0
        while start < len(crops):
            end = start
            while end < len(crops) and crops[end].shape[-2:] == crops[start].shape[-2:]:
                end += 1
            feats.append(self.backbone(torch.cat(crops[start:end])))
            start = end
        return self.head(torch.cat(feats))


def load_backbone(spec, arch="vit_small_patch16_224"):
    """Return a ViT backbone in eval mode.

    spec is one of:
      "official"  - the released DINO weights (timm tag `<arch>.dino`), the upper bound
      "random"    - random initialisation (seed 0), the floor
      a path      - a checkpoint from train_dino.py or the official DINO repo ("teacher" key),
                    or from train_supervised.py ("model" key)
    """
    if spec == "official":
        return build_vit(f"{arch}.dino", pretrained=True).eval()
    if spec == "random":
        torch.manual_seed(0)
        return build_vit(arch).eval()

    # weights_only=False: our own and the official DINO checkpoints store argparse args.
    # Only load checkpoints you produced or downloaded from the official repo.
    ckpt = torch.load(spec, map_location="cpu", weights_only=False)
    saved_args = ckpt.get("args")
    if isinstance(saved_args, dict):
        arch = saved_args.get("arch", arch)
    if "teacher" in ckpt:
        state = {}
        for key, value in ckpt["teacher"].items():
            key = key.removeprefix("module.")
            if key.startswith("backbone."):
                state[key.removeprefix("backbone.")] = value
    elif "model" in ckpt:
        state = {k: v for k, v in ckpt["model"].items() if not k.startswith("head.")}
    else:
        raise ValueError(f"{spec}: expected a 'teacher' or 'model' entry in the checkpoint")
    model = build_vit(arch)
    model.load_state_dict(state)
    return model.eval()
