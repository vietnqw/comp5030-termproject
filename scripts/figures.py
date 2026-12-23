"""Figures for the report, from the saved scores in data/results. Needs no GPU and no PyTorch.

python -m scripts.figures
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS, OUT = Path("data/results"), Path("docs/figures")
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlesize": 10, "axes.titlelocation": "left", "axes.axisbelow": True, "savefig.dpi": 200})


def load(folder, name):
    return json.loads((RESULTS / folder / f"{name}.json").read_text())


def seeds(name):
    return [f"{name}_s{s}" for s in range(3)]


def corloc_by_size(rows, size, groups=5):
    """CorLoc of equal groups of photos, from the smallest objects to the largest. size: one number per photo."""
    order = sorted(range(len(rows)), key=size.__getitem__)
    cuts = [len(rows) * g // groups for g in range(groups + 1)]
    return [100 * sum(rows[i]["box_iou"] >= 0.5 for i in order[a:b]) / (b - a) for a, b in zip(cuts, cuts[1:])]


def draw_corloc():
    """Every seed of every network, on the two test sets."""
    networks = [("Untrained", seeds("random"), GREY), ("Supervised", seeds("supervised"), GREY),
                ("Our DINO", seeds("dino"), BLUE), ("Our DINO + paste", seeds("paste"), ORANGE),
                ("Official DINO", ["official"], GREY)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True, layout="constrained")
    for ax, folder, title in zip(axes, ["test", "voc07"], ["Oxford-IIIT Pet, test", "VOC07"]):
        shown = [n for n in networks if (RESULTS / folder / f"{n[1][0]}.json").exists()]
        for y, (_, files, color) in enumerate(shown):
            values = [load(folder, f)["scores"]["corloc"] for f in files]
            ax.scatter(values, [y] * len(values), s=42, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            ax.annotate(f"{sum(values) / len(values):.1f}", (max(values), y), (7, 0), textcoords="offset points",
                        va="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
        whole = load(folder, "official")["scores"]["whole_photo_corloc"]
        ax.axvline(whole, color=MUTED, linewidth=1, linestyle="--")
        ax.annotate(f"whole photo {whole:.1f}", (whole, 1), (3, 1), xycoords=("data", "axes fraction"),
                    textcoords="offset points", va="top", color=MUTED, fontsize=8)
        ax.set(title=title, xlabel="CorLoc (%)", xlim=(0, 108), ylim=(-0.6, len(shown) - 0.2),
               yticks=range(len(shown)), yticklabels=[n[0] for n in shown])
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.6)
    return fig


def draw_size():
    """Mean of the seeds by object size: a gain from larger boxes would show only on the large objects."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, layout="constrained")
    panels = [("test", "animal_share", "Oxford-IIIT Pet, test", "animal's share of the photo"),
              ("voc07", "whole_photo_iou", "VOC07", "largest object's share of the photo")]
    for ax, (folder, key, title, label) in zip(axes, panels):
        size = [row[key] for row in load(folder, "official")["rows"]]
        for name, files, color in [("Official DINO", ["official"], GREY), ("Our DINO + paste", seeds("paste"), ORANGE),
                                   ("Our DINO", seeds("dino"), BLUE)]:
            runs = [corloc_by_size(load(folder, f)["rows"], size) for f in files]
            ax.plot([sum(r) / len(r) for r in zip(*runs)], color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", label=name)
        size.sort()
        edges = [size[min(len(size) * g // 5, len(size) - 1)] for g in range(6)]
        ax.set(title=title, xlabel=label, ylim=(0, 104), xticks=range(5),
               xticklabels=[f"{100 * a:.0f}-{100 * b:.0f}%" for a, b in zip(edges, edges[1:])])
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    axes[0].set_ylabel("CorLoc (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    return fig


def draw_ablations():
    """What pasting needs in order to help: 100 epochs, seed 0, practice photos."""
    runs = [("No paste (our DINO)", "base100", BLUE), ("Paste on grey", "pastegrey100", GREY),
            ("Paste, mixed target", "pastemixed100", GREY), ("Paste, hard edges", "pastehard100", ORANGE),
            ("Paste (our method)", "paste100", ORANGE)]
    panels = [("CorLoc (%)", lambda n: load("diagnose", n)["corloc"][-1]),
              ("TokenCut mask IoU (%)", lambda n: load("hypotheses", n)["tokencut_mask_iou"]),
              ("Attention mask IoU (%)", lambda n: load("diagnose", n)["mask_iou"][-1])]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True, layout="constrained")
    for ax, (title, score) in zip(axes, panels):
        values = [score(f"{name}_s0") for _, name, _ in runs]
        bars = ax.barh([r[0] for r in runs], values, height=0.6, color=[r[2] for r in runs])
        ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set(title=title, xlim=(0, 88), xticks=[])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
        ax.invert_yaxis() if ax is axes[0] else None  # the panels share this axis
    return fig


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, draw in [("corloc", draw_corloc), ("corloc_by_size", draw_size), ("ablations", draw_ablations)]:
        draw().savefig(OUT / f"{name}.png")
