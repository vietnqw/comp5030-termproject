# Can DINO learn to localize objects with limited data and compute?

COMP5030 term project by Quang-Viet Ngo, Huu-Tuan Nguyen and Thinh-Phat Vo.

We train DINO from scratch on Imagenette and test whether its features can locate pets in Oxford-IIIT Pet,
compared with a supervised, an untrained and the official DINO ViT-S/16.

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync
uv run pytest
```

`AGENTS.md` describes the files, the evaluation rules and how to run on Cheaha.
