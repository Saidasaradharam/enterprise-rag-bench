from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_PATH = Path("assets/reranker-n20-vs-n50.png")

GROUPS = ["N = 20\n(golden_queries.jsonl)", "N = 50\n(golden_queries_50.jsonl)"]

# Verified benchmark figures from results/ snapshots
MRR_HYBRID = [0.804, 0.775]
MRR_RERANK = [0.854, 0.778]
MRR_DELTAS = ["+0.050", "+0.003"]

HIT1_HYBRID = [70.0, 64.0]
HIT1_RERANK = [75.0, 66.0]
HIT1_HYBRID_FRAC = ["14/20", "32/50"]
HIT1_RERANK_FRAC = ["15/20", "33/50"]
HIT1_DELTAS = ["+5.0 pts (+1 query)", "+2.0 pts (+1 query)"]

COLOR_HYBRID = "#475569"   # slate
COLOR_RERANK = "#2563EB"   # blue
COLOR_GAIN_BIG = "#15803D" # green
COLOR_GAIN_SMALL = "#B45309"  # amber
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"


def add_delta_bracket(ax, x_left, x_right, y_base, height, label, color):
    ax.plot(
        [x_left, x_left, x_right, x_right],
        [y_base, y_base + height, y_base + height, y_base],
        color=color,
        linewidth=1.4,
    )
    ax.text(
        (x_left + x_right) / 2,
        y_base + height * 1.45,
        label,
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=color,
    )


def style_axis(ax, title, ylabel, ylim, yticks, yticklabels=None):
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=TEXT_DARK, pad=12)
    ax.set_ylabel(ylabel, fontsize=10.5, color=TEXT_MUTED, labelpad=6)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    if yticklabels is not None:
        ax.set_yticklabels(yticklabels)
    ax.tick_params(axis="x", labelsize=10, colors=TEXT_DARK, length=0, pad=8)
    ax.tick_params(axis="y", labelsize=9.5, colors=TEXT_MUTED, length=0)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.spines["bottom"].set_linewidth(1.0)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.8), dpi=200)
    fig.patch.set_facecolor("white")

    x = np.arange(len(GROUPS))
    width = 0.34

    # --- Left Panel: MRR@5 ---
    b1_h = ax1.bar(
        x - width / 2, MRR_HYBRID, width,
        color=COLOR_HYBRID, label="Hybrid RRF (max_per_doc=1)"
    )
    b1_r = ax1.bar(
        x + width / 2, MRR_RERANK, width,
        color=COLOR_RERANK, label="Reranked (MiniLM-L-6-v2, child, pool=20)"
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(GROUPS)
    style_axis(
        ax1,
        title="MRR@5 (Mean Reciprocal Rank)",
        ylabel="Score (0 to 1)",
        ylim=(0, 1.12),
        yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )

    for bar in list(b1_h) + list(b1_r):
        val = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.018,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=TEXT_DARK,
        )

    mrr_y = [0.945, 0.870]
    mrr_colors = [COLOR_GAIN_BIG, COLOR_GAIN_SMALL]
    for i in range(len(GROUPS)):
        add_delta_bracket(
            ax1, x[i] - width / 2, x[i] + width / 2,
            mrr_y[i], 0.024, MRR_DELTAS[i], mrr_colors[i]
        )

    # --- Right Panel: Hit@1 ---
    b2_h = ax2.bar(x - width / 2, HIT1_HYBRID, width, color=COLOR_HYBRID)
    b2_r = ax2.bar(x + width / 2, HIT1_RERANK, width, color=COLOR_RERANK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(GROUPS)
    style_axis(
        ax2,
        title="Hit@1 (Top-1 Accuracy)",
        ylabel="Queries with #1 Hit",
        ylim=(0, 108),
        yticks=[0, 20, 40, 60, 80, 100],
        yticklabels=["0%", "20%", "40%", "60%", "80%", "100%"],
    )

    for bar, frac in zip(list(b2_h) + list(b2_r), HIT1_HYBRID_FRAC + HIT1_RERANK_FRAC):
        val = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=TEXT_DARK,
        )
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val / 2,
            frac,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="white",
        )

    hit_y = [84.0, 75.5]
    hit_colors = [COLOR_GAIN_BIG, COLOR_GAIN_SMALL]
    for i in range(len(GROUPS)):
        add_delta_bracket(
            ax2, x[i] - width / 2, x[i] + width / 2,
            hit_y[i], 2.5, HIT1_DELTAS[i], hit_colors[i]
        )

    # --- Header, Legend & Footer ---
    fig.suptitle(
        "Reranker Gains at 20 Queries Shrank on MRR at 50",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.96,
    )
    fig.text(
        0.5, 0.902,
        "enterprise-rag-bench  |  159 FastAPI docs (754 parents, 2,904 children)  |  Zero-baseline comparison",
        ha="center",
        va="center",
        fontsize=10,
        color=TEXT_MUTED,
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        ncol=2,
        frameon=False,
        fontsize=10.2,
    )

    fig.text(
        0.5, 0.032,
        "CPU p50 (Stage-1 + Rerank): 1,259 ms at N=20  |  739 ms at N=50 (710 ms rerank-only)  |  N=50 Recall@10: 100.0% -> 98.0%",
        ha="center",
        va="center",
        fontsize=9,
        color=TEXT_MUTED,
    )

    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.155, top=0.765, wspace=0.25)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()