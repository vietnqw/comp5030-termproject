# Can DINO learn to localize objects with limited data and compute?

COMP5030 term project by Quang-Viet Ngo, Huu-Tuan Nguyen and Thinh-Phat Vo.

We train DINO from scratch on Imagenette and test whether its features can locate pets in Oxford-IIIT Pet,
compared with a supervised, an untrained and the official DINO ViT-S/16. Plain DINO does not localize them (CorLoc 48.8%):
it describes a photo by its background. Pasting half of its small crops on other photos raises this to 68.8%.

- [docs/report.md](docs/report.md): the draft report, with all results and limits
- [docs/study-guide.md](docs/study-guide.md): what to know for the talk and the Q&A

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync
uv run pytest
```

`AGENTS.md` describes the files, the evaluation rules and how to run on Cheaha.
