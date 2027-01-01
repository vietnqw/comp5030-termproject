"""Why does our DINO not find the animal? Does its description of a photo follow the animal or the background?

python -m scripts.diagnose scratch/dino_s0/final.pth scratch/paste_s0/final.pth official
Each Oxford-IIIT Pet practice photo is described (class token) three times: whole, the animal alone and the background
alone, with the rest grey. The score is how similar the whole photo is to the animal, minus how similar it is to the
background (cosine similarity). Above 0, the description follows the animal; below 0, the background.
Uses the correct masks, so it only explains a network and is never part of our method.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import BACKGROUND, OxfordPet
from src.models import load_encoder


def three_views(photo, mask):
    """Returns [3, 3, 224, 224]: the whole photo, the animal alone and the background alone."""
    photo = F.interpolate(photo[None], (224, 224), mode="bicubic", antialias=True)
    animal = F.interpolate((mask != BACKGROUND).float()[None, None], (224, 224), mode="nearest")
    return torch.cat([photo, photo * animal, photo * (1 - animal)])  # 0 is the mean colour after normalizing


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    args = parser.parse_args()
    for source in args.encoders:
        name = source if source in ("official", "random") else Path(source).parent.name
        vit = load_encoder(source).cuda()
        rows = []
        for photo, mask, _, _ in DataLoader(OxfordPet("trainval"), batch_size=None, num_workers=8):
            whole, animal, background = vit(three_views(photo, mask).cuda())
            rows.append((F.cosine_similarity(whole, animal, 0) - F.cosine_similarity(whole, background, 0)).item())
        score = sum(rows) / len(rows)
        print(name, round(score, 3), flush=True)
        out = Path("data/results/diagnose") / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"animal_minus_background": score, "rows": rows}))


if __name__ == "__main__":
    main()
