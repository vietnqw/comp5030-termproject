"""Open the three photo datasets. Every training and scoring script reads photos from here."""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.datasets import Imagenette

ROOT = "data/datasets"
# ImageNet mean and standard deviation, as in the DINO paper's code.
TO_TENSOR = T.Compose([T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
# For testing on whole photos, as in the DINO paper's code.
CENTER_CROP = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), TO_TENSOR])
ANIMAL, BACKGROUND, BORDER = 1, 2, 3  # pixel values in the Oxford-IIIT Pet masks
# The dataset's masks for these photos are blank, so there is no correct answer to score against.
BLANK_MASKS = {
    "Egyptian_Mau_162", "Egyptian_Mau_165", "Egyptian_Mau_196", "leonberger_18", "miniature_pinscher_14",
    "saint_bernard_108", "saint_bernard_15",  # trainval
    "Egyptian_Mau_20", "Persian_259", "japanese_chin_199", "keeshond_7", "saint_bernard_60", "saint_bernard_78",
    "wheaten_terrier_195",  # test
}


def imagenette(split, transform, root=ROOT):
    """(photo, category) pairs. split: "train" (9,469 photos) or "val" (3,925)."""
    return Imagenette(root, split, size="320px", transform=transform)


class PhotosWithObjects(Dataset):
    """The Imagenette training photos, cut by crops together with the object masks from scripts/find_objects.py."""

    def __init__(self, path, crops):
        self.photos, self.crops = imagenette("train", None), crops
        saved = np.load(path)
        self.masks = [saved[f"arr_{i}"] for i in range(len(self.photos))]
        for i, mask in enumerate(self.masks):
            edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
            # A mask along much of the photo's edge is often the background: on the Oxford-IIIT Pet practice photos
            # this rule lowers the share of wrong masks (IoU below 0.2) from 21% to 7%. Then use the whole photo.
            if edge.mean() > 0.2:
                self.masks[i] = np.ones_like(mask)

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, i):
        photo, category = self.photos[i]
        mask = self.masks[i]
        if mask.shape != (-(-photo.height // 16), -(-photo.width // 16)):
            raise ValueError(f"mask {i} does not fit its photo: were the photos in another order?")
        pixels = mask.repeat(16, 0).repeat(16, 1)[:photo.height, :photo.width]
        return self.crops(photo, Image.fromarray(pixels.astype(np.uint8) * 255)), category


class OxfordPet(Dataset):
    """split: "trainval" (3,673 photos, for development) or "test" (3,662, for the final scores).

    Returns the photo [3, H, W], its mask [H, W], the correct box (x1, y1, x2, y2), and whether it shows a cat.
    """

    def __init__(self, split, root=ROOT):
        self.root = Path(root) / "oxford-iiit-pet"
        # Each line is: name, breed, species (1 = cat, 2 = dog), breed within the species.
        rows = [line.split() for line in (self.root / f"annotations/{split}.txt").read_text().splitlines()]
        self.rows = [row for row in rows if row[0] not in BLANK_MASKS]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        name, _, species, _ = self.rows[i]
        photo = Image.open(self.root / f"images/{name}.jpg").convert("RGB")
        mask = Image.open(self.root / f"annotations/trimaps/{name}.png")
        # TokenCut compares all pairs of patches, so shrink large photos to about the size of VOC07 photos.
        scale = min(1, 480 / max(photo.size))
        size = round(photo.width * scale), round(photo.height * scale)
        photo, mask = photo.resize(size, Image.BICUBIC), np.array(mask.resize(size, Image.NEAREST))
        # Border pixels are left out: many masks have a false border line along the edge of the photo.
        ys, xs = np.nonzero(mask == ANIMAL)
        box = torch.tensor([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        return TO_TENSOR(photo), torch.from_numpy(mask), box, species == "1"


class VOC07(Dataset):
    """The 5,011 trainval photos, used to check TokenCut. Returns the photo and the boxes of all its objects."""

    def __init__(self, root=ROOT):
        self.root = Path(root) / "VOCdevkit/VOC2007"
        self.names = (self.root / "ImageSets/Main/trainval.txt").read_text().split()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        photo = Image.open(self.root / f"JPEGImages/{self.names[i]}.jpg").convert("RGB")
        objects = ET.parse(self.root / f"Annotations/{self.names[i]}.xml").findall("object")
        boxes = torch.tensor([[int(float(o.find(f"bndbox/{k}").text)) for k in ("xmin", "ymin", "xmax", "ymax")]
                              for o in objects])
        boxes[:, :2] -= 1  # VOC counts pixels from 1
        return TO_TENSOR(photo), boxes
