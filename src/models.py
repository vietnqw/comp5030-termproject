"""The ViT-S/16 shared by every experiment: build it, load an encoder, read its features."""
import timm
import torch

PATCH = 16


def build_vit(**kwargs):
    """ViT-S/16 without a classifier. Accepts any image size that is a multiple of 16."""
    return timm.create_model("vit_small_patch16_224", num_classes=0, dynamic_img_size=True, **kwargs)


def load_encoder(source, seed=0):
    """source: "official" (DINO on ImageNet), "random" (untrained), or the path of saved ViT weights.

    Both training scripts save weights with torch.save(vit.state_dict(), path).
    """
    if source == "official":
        return build_vit(pretrained=True, pretrained_cfg="dino").eval()
    torch.manual_seed(seed)
    vit = build_vit()
    if source != "random":
        vit.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    return vit.eval()


@torch.no_grad()
def encode(vit, images):
    """images: normalized [B, 3, H, W]. With h = H/16 and w = W/16, returns

    cls:  [B, 384]          class token, for 20-NN
    keys: [B, h*w, 384]     last-block patch keys, row by row, for TokenCut
    attn: [B, heads, h, w]  last-block attention from the class token to each patch, for masks
    """
    block = vit.blocks[-1].attn
    saved = {}
    # timm's fast attention never exposes its weights, so recompute them from qkv.
    hook = block.qkv.register_forward_hook(lambda module, args, output: saved.update(qkv=output))
    try:
        cls = vit(images)
    finally:
        hook.remove()

    B, N, _ = saved["qkv"].shape
    q, k, _ = saved["qkv"].float().reshape(B, N, 3, block.num_heads, -1).permute(2, 0, 3, 1, 4)
    attn = (q[:, :, :1] @ k.transpose(-2, -1) * block.scale).softmax(dim=-1)
    h, w = images.shape[-2] // PATCH, images.shape[-1] // PATCH
    keys = k.transpose(1, 2).reshape(B, N, -1)[:, 1:]
    return cls, keys, attn[:, :, 0, 1:].reshape(B, -1, h, w)
