"""Tables and figures for the report, from the saved scores in data/results. Needs no GPU.

python -m scripts.figures
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle

from src.data import OxfordPet, imagenette
from src.dino import Crops, paste_on_others

RESULTS, OUT = Path("data/results"), Path("docs/figures")
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"
NETWORKS = [("Untrained", "random", GREY), ("Supervised", "supervised", GREY),
            ("DINO without small crops", "dino_nosmall", BLUE), ("Our DINO", "dino", BLUE),
            ("Our DINO + paste", "paste", ORANGE), ("Official DINO", "official", GREY)]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlesize": 10, "axes.titlelocation": "left", "axes.axisbelow": True, "savefig.dpi": 200})


def load(folder, name):
    """The result files of a network: one for the official DINO, otherwise one for each seed."""
    names = [name] if name == "official" else [f"{name}_s{s}" for s in range(3)]
    return [json.loads((RESULTS / folder / f"{n}.json").read_text()) for n in names]


def mean(values):
    return sum(values) / len(values)


def corloc_by_size(rows, size, groups=5):
    """CorLoc of equal groups of photos, from the smallest objects to the largest. size: one number per photo."""
    order = sorted(range(len(rows)), key=size.__getitem__)
    cuts = [len(rows) * g // groups for g in range(groups + 1)]
    return [100 * mean([rows[i]["box_iou"] >= 0.5 for i in order[a:b]]) for a, b in zip(cuts, cuts[1:])]


def print_table():
    columns = [("test", "corloc"), ("test", "corloc_70"), ("test", "corloc_cats"), ("test", "corloc_dogs"),
               ("voc07", "corloc"), ("test", "mask_iou"), ("imagenette", "knn_accuracy")]
    print("| | " + " | ".join(f"{folder}: {key}" for folder, key in columns) + " |\n" + "|---" * (len(columns) + 1) + "|")
    for label, name, _ in NETWORKS:
        cells = [" / ".join(f"{run['scores'][key]:.1f}" for run in load(folder, name)) for folder, key in columns]
        means = [f"**{mean([run['scores'][key] for run in load(folder, name)]):.1f}**" for folder, key in columns]
        print(f"| {label} | " + " | ".join(f"{m} ({c})" for m, c in zip(means, cells)) + " |")
    for label, name, _ in NETWORKS:
        hard = [[row["box_iou"] >= 0.5 for row in run["rows"] if row["fixed_box_iou"] < 0.5] for run in load("test", name)]
        print(label, "where the fixed box fails:", [round(100 * mean(h), 1) for h in hard], "mean", round(100 * mean(sum(hard, [])), 1))
    simple = load("test", "official")[0]["scores"]
    print({key: round(value, 1) for key, value in simple.items() if "fixed" in key or "whole" in key})


def draw_corloc():
    """Every seed of every network, on the two sets of photos."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, layout="constrained")
    for ax, folder, title in zip(axes, ["test", "voc07"], ["Oxford-IIIT Pet, test photos", "VOC07"]):
        for y, (_, name, color) in enumerate(NETWORKS):
            values = [run["scores"]["corloc"] for run in load(folder, name)]
            ax.scatter(values, [y] * len(values), s=42, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            ax.annotate(f"{mean(values):.1f}", (max(values), y), (7, 0), textcoords="offset points", va="center",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5}, zorder=2)
        scores = load(folder, "official")[0]["scores"]
        for key, label, style, side in [("whole_photo_corloc", "whole photo", "--", "right"),
                                        ("fixed_box_corloc", "fixed box", ":", "left")]:
            if key in scores:
                ax.axvline(scores[key], color=MUTED, linewidth=1, linestyle=style, zorder=1)
                ax.annotate(f"{label} {scores[key]:.1f}", (scores[key], 1), (0, 2), xycoords=("data", "axes fraction"),
                            textcoords="offset points", ha=side, color=MUTED, fontsize=7.5)
        ax.set(xlabel="CorLoc (%)", xlim=(0, 108), ylim=(-0.5, 5.5), yticks=range(len(NETWORKS)),
               yticklabels=[n[0] for n in NETWORKS])
        ax.set_title(title, pad=16)
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.6)
    return fig


def draw_size():
    """If our boxes were only larger, the gain would show on the large animals alone."""
    fig, ax = plt.subplots(figsize=(4.6, 2.9), layout="constrained")
    size = [row["animal_share"] for row in load("test", "official")[0]["rows"]]
    for label, name, color in [NETWORKS[5], NETWORKS[4], NETWORKS[3]]:
        groups = [mean(g) for g in zip(*(corloc_by_size(run["rows"], size) for run in load("test", name)))]
        ax.plot(groups, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor="white")
        ax.annotate(label, (4, groups[-1]), (8, 0), textcoords="offset points", va="center")
    size.sort()
    edges = [size[min(len(size) * g // 5, len(size) - 1)] for g in range(6)]
    ax.set(xlabel="the animal's share of the photo", ylabel="CorLoc (%)", ylim=(0, 104), xlim=(-0.2, 6), xticks=range(5),
           xticklabels=[f"{100 * a:.0f}-{100 * b:.0f}%" for a, b in zip(edges, edges[1:])])
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    return fig


def draw_controls():
    """What pasting needs in order to help: 100 epochs, seed 0, practice photos."""
    runs = [("No pasting (our DINO)", "base100", BLUE), ("Paste on plain grey", "pastegrey100", GREY),
            ("Paste on a photo, mixed target", "pastemixed100", GREY), ("Paste on a photo (ours)", "paste100", ORANGE)]
    values = [json.loads((RESULTS / f"trainval/{name}_s0.json").read_text())["scores"]["corloc"] for _, name, _ in runs]
    fig, ax = plt.subplots(figsize=(4.6, 1.8), layout="constrained")
    bars = ax.barh([r[0] for r in runs], values, height=0.6, color=[r[2] for r in runs])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set(title="CorLoc (%), practice photos", xlim=(0, 88), xticks=[])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    ax.invert_yaxis()
    return fig


def plain(photo):
    """A normalized photo, ready to show."""
    std, average = torch.tensor([0.229, 0.224, 0.225]), torch.tensor([0.485, 0.456, 0.406])
    return (photo * std[:, None, None] + average[:, None, None]).clamp(0, 1).permute(1, 2, 0)


def draw_method():
    """Small crops before and after pasting."""
    torch.manual_seed(0)
    photos = imagenette("train", Crops(6))
    small = torch.stack([photos[i][0][2] for i in torch.randperm(len(photos))[:6].tolist()])
    pasted, _ = paste_on_others(small, torch.ones(6, dtype=torch.bool))
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.5), layout="constrained")
    for row, images, label in zip(axes, [small, pasted], ["small crop", "pasted on the\ncrop to its left"]):
        for ax, image in zip(row, images):
            ax.imshow(plain(image))
            ax.set(xticks=[], yticks=[])
        row[0].set_ylabel(label)
    return fig


def draw_examples():
    """Boxes on test photos picked at random, not chosen by us. Seed 0 of each network."""
    photos = OxfordPet("test")
    ours, before = load("test", "paste")[0]["rows"], load("test", "dino")[0]["rows"]
    picked = torch.randperm(len(photos), generator=torch.Generator().manual_seed(0))[:8].tolist()
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.2), layout="constrained")
    for ax, i in zip(axes.flat, picked):
        ax.imshow(plain(photos[i][0]))
        for (x1, y1, x2, y2), color, style in [(ours[i]["right_box"], "white", "-"), (before[i]["box"], BLUE, "--"),
                                               (ours[i]["box"], ORANGE, "-")]:
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2, linestyle=style))
        ax.set_title(f"IoU {before[i]['box_iou']:.2f} → {ours[i]['box_iou']:.2f}", fontsize=8)
        ax.axis("off")
    fig.suptitle("White: correct. Blue, dashed: our DINO. Orange: our DINO + paste.", fontsize=9)
    return fig


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    print_table()
    for name, draw in [("corloc", draw_corloc), ("corloc_by_size", draw_size), ("controls", draw_controls),
                       ("method", draw_method), ("examples", draw_examples)]:
        draw().savefig(OUT / f"{name}.png")
