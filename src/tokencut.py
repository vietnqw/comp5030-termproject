"""Find the object in a photo from a network's patches: a box with TokenCut, a mask with attention."""
import torch
import torch.nn.functional as F
from scipy.ndimage import label

from src.models import PATCH


def split_vector(keys):
    """The vector that TokenCut splits the patches by. keys: [h*w, dim] patch keys. Returns [h*w]."""
    keys = F.normalize(keys.double(), dim=-1)
    # Connect patches whose similarity is above 0.2. The small value keeps the graph connected.
    edges = torch.where(keys @ keys.T > 0.2, 1.0, 1e-5).double()
    # Normalized cut: solve (D - E) x = lambda D x through the equivalent symmetric problem.
    scale = edges.sum(1).rsqrt()
    laplacian = torch.eye(len(keys), dtype=edges.dtype, device=edges.device) - scale[:, None] * edges * scale
    return torch.linalg.eigh(laplacian).eigenvectors[:, 1] * scale


def tokencut(keys, h, w):
    """TokenCut (Wang et al., 2022, Sec. 3). keys: [h*w, dim] patch keys. Returns the object's patches, [h, w] bool."""
    second = split_vector(keys)
    # The object is the side that holds the most extreme patch.
    group = second > second.mean()
    seed = second.abs().argmax().item()
    if not group[seed]:
        group = ~group
    # Keep only the connected part around that patch.
    parts, _ = label(group.reshape(h, w).cpu().numpy())
    return torch.from_numpy(parts == parts[divmod(seed, w)])


def attention_mask(attn, keep=0.6):
    """attn: [..., heads, h, w]. Average the heads, then keep the top patches holding 60% of the attention (DINO
    paper). Returns [..., h, w].

    The paper shows the best head. We average, because picking a head would need the correct answers.
    """
    attn = attn.mean(-3)
    values, order = attn.flatten(-2).sort()
    top = values.cumsum(-1) / values.sum(-1, keepdim=True) > 1 - keep
    return torch.zeros_like(top).scatter(-1, order, top).reshape(attn.shape)


def patches_to_box(patches, height, width):
    """The box (x1, y1, x2, y2) in pixels around the chosen patches, cut off at the edge of the photo."""
    ys, xs = patches.nonzero(as_tuple=True)
    return torch.tensor([xs.min() * PATCH, ys.min() * PATCH,
                         min((xs.max() + 1) * PATCH, width), min((ys.max() + 1) * PATCH, height)])


def patches_to_pixels(patches, height, width):
    return patches.repeat_interleave(PATCH, 0).repeat_interleave(PATCH, 1)[:height, :width]
