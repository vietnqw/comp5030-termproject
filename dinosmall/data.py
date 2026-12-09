"""Datasets and augmentations: Imagenette (training), Oxford-IIIT Pet and VOC07 (object discovery)."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.datasets import FakeData, Imagenette, OxfordIIITPet, VOCDetection

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
NORMALIZE = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
BICUBIC = T.InterpolationMode.BICUBIC
NUM_CLASSES = 10  # Imagenette (and our FakeData stand-in)


def to_rgb(img):
    return img.convert("RGB")


class MultiCropTransform:
    """DINO augmentation: 2 global views + `n_local` local views of one image (paper Sec. 3.1)."""

    def __init__(self, global_size=224, local_size=96, n_local=6,
                 global_scale=(0.4, 1.0), local_scale=(0.05, 0.4)):
        flip_color = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.2),
        ])

        def blur(p):
            return T.RandomApply([T.GaussianBlur(23, sigma=(0.1, 2.0))], p=p)

        def crop(size, scale):
            return T.RandomResizedCrop(size, scale=scale, interpolation=BICUBIC)

        self.global1 = T.Compose([crop(global_size, global_scale), flip_color, blur(1.0), NORMALIZE])
        self.global2 = T.Compose([crop(global_size, global_scale), flip_color, blur(0.1),
                                  T.RandomSolarize(128, p=0.2), NORMALIZE])
        self.local = T.Compose([crop(local_size, local_scale), flip_color, blur(0.5), NORMALIZE])
        self.n_local = n_local

    def __call__(self, img):
        img = to_rgb(img)
        return [self.global1(img), self.global2(img)] + [self.local(img) for _ in range(self.n_local)]


def eval_transform(size=224):
    """Resize + centre crop, as in DINO's k-NN and linear evaluation."""
    return T.Compose([T.Lambda(to_rgb), T.Resize(size * 256 // 224, interpolation=BICUBIC),
                      T.CenterCrop(size), NORMALIZE])


def supervised_transform(size=224):
    """Augmentation for the supervised ViT baseline."""
    return T.Compose([T.Lambda(to_rgb), T.RandomResizedCrop(size, interpolation=BICUBIC),
                      T.RandomHorizontalFlip(), T.TrivialAugmentWide(), NORMALIZE])


def imagenette(root, split, transform, size="320px"):
    """Imagenette from torchvision, downloaded on first use (9,469 train / 3,925 val images)."""
    try:
        return Imagenette(root, split=split, size=size, transform=transform)
    except RuntimeError:  # not downloaded yet
        return Imagenette(root, split=split, size=size, transform=transform, download=True)


def classification_set(name, root, split, transform, imagenette_size="320px", fake_size=32):
    """name="fake" gives random images, for smoke tests without downloading anything."""
    if name == "fake":
        offset = 0 if split == "train" else fake_size
        return FakeData(fake_size, (3, 64, 64), NUM_CLASSES, transform, random_offset=offset)
    return imagenette(root, split, transform, imagenette_size)


def pet_target(trimap):
    """Oxford Pet trimap (1 = pet, 2 = background, 3 = border) -> target dict.

    The border is ignored when scoring masks. The box covers pet + border; Pet only ships
    head boxes, so the whole-animal box comes from the mask (our choice, stated in the report).
    """
    trimap = np.asarray(trimap)
    ys, xs = np.nonzero(trimap != 2)
    if len(xs) == 0:
        box = [0, 0, trimap.shape[1], trimap.shape[0]]
    else:
        box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    return {
        "fg": torch.from_numpy(trimap == 1),
        "ignore": torch.from_numpy(trimap == 3),
        "boxes": torch.tensor([box], dtype=torch.float32),
    }


class PetDiscovery(Dataset):
    """Oxford-IIIT Pet test split (3,669 images): normalised image + target from pet_target."""

    def __init__(self, root, max_side=480, download=True):
        self.ds = OxfordIIITPet(root, split="test", target_types="segmentation", download=download)
        self.max_side = max_side
        # torchvision only checks that the folders exist, so an interrupted extraction passes.
        missing = [p for p in self.ds._images + self.ds._segs if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} Pet files missing (e.g. {missing[0]}): extraction was "
                                    f"interrupted. Delete {self.ds._base_folder} and run download_data.py again.")

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, trimap = self.ds[i]
        img = to_rgb(img)
        scale = self.max_side / max(img.size) if self.max_side else 1.0
        if scale < 1:
            size = (round(img.width * scale), round(img.height * scale))
            img, trimap = img.resize(size, Image.BICUBIC), trimap.resize(size, Image.NEAREST)
        return NORMALIZE(img), pet_target(trimap)


def voc_boxes(annotation):
    """VOC xml dict (as parsed by torchvision) -> [M, 4] boxes in 0-based x1, y1, x2, y2.

    Like LOST/TokenCut, keeps every object (including 'difficult') and shifts x1, y1 by -1.
    """
    objects = annotation["annotation"]["object"]
    if isinstance(objects, dict):
        objects = [objects]
    boxes = torch.tensor([[float(o["bndbox"][k]) for k in ("xmin", "ymin", "xmax", "ymax")]
                          for o in objects])
    boxes[:, :2] -= 1
    return boxes


class VOCDiscovery(Dataset):
    """PASCAL VOC07 trainval (5,011 images), as in the LOST/TokenCut CorLoc benchmark.

    Expects <data_root>/VOCdevkit/VOC2007. download=True fetches it with torchvision
    (the official server is often slow; a manual download into that folder also works).
    """

    def __init__(self, root, download=False):
        self.ds = VOCDetection(root, year="2007", image_set="trainval", download=download)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, annotation = self.ds[i]
        return NORMALIZE(to_rgb(img)), {"boxes": voc_boxes(annotation)}


def denormalize(img):
    """Normalised [3, H, W] tensor -> [H, W, 3] float array in 0..1, for plotting."""
    mean, std = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]
    return (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
