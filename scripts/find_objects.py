"""Find the object in each training photo with TokenCut, to paste only the object in a second round of training (P3).

python -m scripts.find_objects scratch/paste100_s0/final.pth scratch/paste_s0/final.pth
For each network, writes to data/results/objects: <name>_train.npz, one [h, w] mask of patches for each Imagenette
training photo, in the dataset's order; <name>_view.jpg, some of these masks, to look at; and <name>_pets.npz, the
masks of the first 1,000 Oxford-IIIT Pet practice photos with their IoU, because Imagenette has no correct masks.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision.utils import make_grid

from src.data import TO_TENSOR, OxfordPet, imagenette
from src.models import PATCH, encode, load_encoder
from src.tokencut import patches_to_pixels, tokencut
from scripts.evaluate import mask_iou

OUT = Path("data/results/objects")


def object_patches(vit, photo):
    """The photo is padded on the right and at the bottom to whole patches, so the mask covers the padding too."""
    height, width = photo.shape[1:]
    _, keys, attn = encode(vit, F.pad(photo, (0, -width % PATCH, 0, -height % PATCH))[None].cuda())
    return tokencut(keys[0], *attn.shape[-2:])


def overlay(photo, patches):
    """The photo with everything outside the mask darkened, as a 160 x 160 picture with values from 0 to 1."""
    std, mean = torch.tensor([0.229, 0.224, 0.225]), torch.tensor([0.485, 0.456, 0.406])
    plain = (photo * std[:, None, None] + mean[:, None, None]).clamp(0, 1)
    shown = plain * (0.2 + 0.8 * patches_to_pixels(patches, *photo.shape[1:]))
    return F.interpolate(shown[None], (160, 160), mode="bilinear", antialias=True)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train = imagenette("train", TO_TENSOR)
    pets = Subset(OxfordPet("trainval"), range(1000))
    viewed = set(np.random.default_rng(0).choice(len(train), 64, replace=False).tolist())  # the same for every network

    for source in args.encoders:
        name = source if source == "official" else Path(source).parent.name
        vit = load_encoder(source).cuda()
        masks, ious = [], []
        for photo, mask, _, _ in DataLoader(pets, batch_size=None, num_workers=8):
            masks.append(object_patches(vit, photo))
            ious.append(mask_iou(patches_to_pixels(masks[-1], *photo.shape[1:]), mask))
        np.savez_compressed(OUT / f"{name}_pets.npz", *[m.numpy() for m in masks], iou=np.array(ious))
        print(name, "pets: mean IoU", round(100 * np.mean(ious), 1), "share of masks with IoU below 0.2",
              np.mean(np.array(ious) < 0.2), "above 0.5", np.mean(np.array(ious) > 0.5))

        masks, views = [], []
        for i, (photo, _) in enumerate(DataLoader(train, batch_size=None, num_workers=8)):
            masks.append(object_patches(vit, photo))
            if i in viewed:
                views.append(overlay(photo, masks[-1]))
        np.savez_compressed(OUT / f"{name}_train.npz", *[m.numpy() for m in masks])
        grid = (255 * make_grid(views, nrow=8)).byte().permute(1, 2, 0).numpy()
        Image.fromarray(grid).save(OUT / f"{name}_view.jpg")
        area = np.array([m.float().mean().item() for m in masks])
        print(name, "train: share of the photo covered, 10/50/90%", np.quantile(area, [0.1, 0.5, 0.9]).round(2))


if __name__ == "__main__":
    main()
