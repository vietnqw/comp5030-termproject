"""Download every dataset and the official DINO weights once, before the GPU jobs start.

Run as one job so parallel jobs never download the same files at the same time:
    sbatch jobs/cpu.sbatch download_data.py
"""
import argparse
from pathlib import Path

from dinosmall.data import PetDiscovery, VOCDiscovery, imagenette
from dinosmall.models import load_backbone


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/datasets")
    args = p.parse_args(argv)
    root = Path(args.data_root)
    root.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        print(f"Imagenette {split}: {len(imagenette(root, split, None))} images")
    print(f"Oxford-IIIT Pet test: {len(PetDiscovery(root))} images")
    voc_ready = (root / "VOCdevkit" / "VOC2007").exists()
    print(f"VOC07 trainval: {len(VOCDiscovery(root, download=not voc_ready))} images")
    load_backbone("official")  # caches the timm/Hugging Face weights in ~/.cache
    print("official DINO ViT-S/16 weights cached")


if __name__ == "__main__":
    main()
