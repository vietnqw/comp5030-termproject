"""TokenCut (Wang et al., CVPR 2022): unsupervised object discovery with Normalized Cut."""
import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F


def tokencut(keys, grid_hw, tau=0.2, eps=1e-5):
    """
    keys: [h*w, dim] patch features of one image (on any device; the GPU is fastest).
    1. Graph: edge weight 1 if cosine similarity > tau, else eps.
    2. Normalized Cut: second smallest generalized eigenvector x of (D - A) x = lambda D x.
       Solved as the standard problem (I - D^-1/2 A D^-1/2) y = lambda y, x = D^-1/2 y,
       with torch, so it runs on the GPU instead of a CPU LAPACK call per image.
    3. Split patches at the eigenvector's mean; the side with the largest |value| (the seed)
       is the foreground.
    Returns (foreground [h, w] bool, seed index into h*w, eigenvector [h, w]).
    """
    feats = F.normalize(keys.double(), dim=-1)
    A = torch.where(feats @ feats.T > tau, 1.0, eps).double()
    d_inv_sqrt = A.sum(dim=1).rsqrt()
    laplacian = torch.eye(len(A), dtype=A.dtype, device=A.device) - d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :]
    _, vectors = torch.linalg.eigh(laplacian)  # eigenvalues ascending
    vec = (d_inv_sqrt * vectors[:, 1]).cpu().numpy()
    foreground = vec > vec.mean()
    seed = int(np.argmax(np.abs(vec)))
    if not foreground[seed]:
        foreground, vec = ~foreground, -vec
    return foreground.reshape(grid_hw), seed, vec.reshape(grid_hw)


def box_from_mask(foreground, seed, patch, image_hw):
    """Keep the connected part of the foreground that contains the seed.

    Returns (box [x1, y1, x2, y2] in pixels, clipped to the image, and that part's [h, w] mask).
    """
    labels, _ = scipy.ndimage.label(foreground)
    component = labels == labels.flat[seed]
    ys, xs = np.nonzero(component)
    box = np.array([
        xs.min() * patch,
        ys.min() * patch,
        min((xs.max() + 1) * patch, image_hw[1]),
        min((ys.max() + 1) * patch, image_hw[0]),
    ], dtype=np.float64)
    return box, component
