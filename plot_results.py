"""Summary table, k-NN vs Jaccard scatter (E10), and training curves.

Example:
    python plot_results.py --runs scratch/runs/E1_dino scratch/runs/E5_no_momentum scratch/runs/E6_no_centering
Reads data/results/*.json and <run>/log.jsonl; writes data/figures/summary.md, scatter.png, curves.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dinosmall.utils import read_jsonl  # noqa: E402

COLUMNS = ["knn", "linear", "pet_jaccard_mean_attn", "pet_jaccard_best_head",
           "pet_jaccard_tokencut", "pet_corloc", "voc07_corloc"]


def summary_table(results):
    lines = ["| run | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for name, values in results.items():
        cells = []
        for col in COLUMNS:
            v = values.get(col)
            # knn/linear are fractions; discovery metrics are already percentages
            cells.append("" if v is None else f"{100 * v:.1f}" if col in ("knn", "linear") else f"{v:.1f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="data/results")
    p.add_argument("--runs", nargs="*", default=[], help="training run folders with log.jsonl")
    p.add_argument("--out", default="data/figures")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {f.stem: json.loads(f.read_text()) for f in sorted(Path(args.results_dir).glob("*.json"))}
    (out / "summary.md").write_text(summary_table(results))

    points = [(n, v["knn"], v["pet_jaccard_mean_attn"]) for n, v in results.items()
              if "knn" in v and "pet_jaccard_mean_attn" in v]
    if points:
        fig, ax = plt.subplots(figsize=(5, 4))
        for name, knn, jac in points:
            ax.scatter(100 * knn, jac)
            ax.annotate(name, (100 * knn, jac), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("k-NN top-1 on Imagenette (%)")
        ax.set_ylabel("Pet Jaccard, mean-head attention (%)")
        fig.tight_layout()
        fig.savefig(out / "scatter.png", dpi=150)

    if args.runs:
        keys = ["loss", "teacher_entropy", "kl", "knn"]
        fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.5))
        for run in args.runs:
            log = read_jsonl(Path(run) / "log.jsonl")
            for ax, key in zip(axes, keys):
                pts = [(r["epoch"], r[key]) for r in log if key in r]
                if pts:
                    ax.plot(*zip(*pts), label=Path(run).name)
        for ax, key in zip(axes, keys):
            ax.set_title(key)
            ax.set_xlabel("epoch")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "curves.png", dpi=150)
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
