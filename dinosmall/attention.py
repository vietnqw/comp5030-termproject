"""Read the last block's self-attention and keys out of a timm ViT."""
import torch


@torch.no_grad()
def attention_and_keys(backbone, images):
    """
    images: [B, 3, H, W] with H and W multiples of the patch size.
    Returns
      cls_attn: [B, heads, h, w]  attention from [CLS] to every patch in the last block
      keys:     [B, h*w, dim]     last-block keys of the patches, heads concatenated (LOST/TokenCut)

    We hook the qkv projection instead of reading the attention matrix, because timm's fused
    attention kernel never materialises it.
    """
    attn = backbone.blocks[-1].attn
    store = {}
    hook = attn.qkv.register_forward_hook(lambda module, inputs, output: store.update(qkv=output))
    try:
        backbone.forward_features(images)
    finally:
        hook.remove()

    qkv = store["qkv"].float()
    B, N, _ = qkv.shape
    q, k, _ = qkv.reshape(B, N, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)  # each [B, heads, N, hd]
    q, k = attn.q_norm(q), attn.k_norm(k)  # nn.Identity in a standard ViT
    weights = (q @ k.transpose(-2, -1) * attn.scale).softmax(dim=-1)

    n_prefix = backbone.num_prefix_tokens
    patch_h, patch_w = backbone.patch_embed.patch_size
    h, w = images.shape[-2] // patch_h, images.shape[-1] // patch_w
    cls_attn = weights[:, :, 0, n_prefix:].reshape(B, attn.num_heads, h, w)
    keys = k.transpose(1, 2).reshape(B, N, -1)[:, n_prefix:]
    return cls_attn, keys


def mass_mask(attn, keep=0.6):
    """True for the fewest tokens that together hold `keep` of the attention mass (last dim).

    This is the thresholding in DINO's visualize_attention.py.
    """
    values, order = attn.sort(dim=-1)  # ascending
    values = values / values.sum(dim=-1, keepdim=True)
    kept_sorted = values.cumsum(dim=-1) > (1 - keep)
    return torch.zeros_like(kept_sorted).scatter(-1, order, kept_sorted)
