"""Generate 300-DPI publication & launch highlight figures for Paper #9 / Axyndra-4B-R2.

All numbers match verified immutable JSON logs in results/ verbatim.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "text.color": "#0f172a",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})

BG = "#f8fafc"
CARD_BG = "#ffffff"
BORDER = "#e2e8f0"
INK = "#0f172a"
MUTED = "#64748b"
BASE_GRAY = "#cbd5e1"
SLATE = "#94a3b8"
PURPLE = "#7c3aed"
LAVENDER = "#a78bfa"
TEAL = "#0d9488"
INDIGO = "#4f46e5"
EMERALD = "#059669"
EMERALD_BG = "#ecfdf5"
ROSE = "#e11d48"
GOLD = "#d97706"
GOLD_BG = "#fffbeb"

OUT_DIRS = [
    Path(r"C:\Users\chris\Desktop\Axyndra Research\axyndra-path-b\figures"),
    Path(r"C:\Users\chris\.gemini\antigravity\brain\37dd86b7-1819-499f-951e-af26342c4d5d"),
]


def save_fig(fig: plt.Figure, filename: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        p = d / filename
        fig.savefig(p, dpi=300, facecolor=fig.get_facecolor())
        print(f"[SAVED] {p} ({p.stat().st_size:,} bytes)")
    plt.close(fig)


def add_round_card(
    ax: plt.Axes, x: float, y: float, w: float, h: float,
    facecolor: str = CARD_BG, edgecolor: str = BORDER, lw: float = 1.1,
    radius: float = 0.016, zorder: int = 1,
) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
        transform=ax.transAxes, clip_on=False, zorder=zorder,
    ))


def make_hero_card() -> None:
    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    bg = fig.add_axes([0, 0, 1, 1], frameon=False)
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")
    bg.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=BG, zorder=0))
    bg.add_patch(plt.Rectangle((0, 0.986), 1, 0.014, facecolor=PURPLE, zorder=2))

    # Header
    bg.text(
        0.035, 0.935,
        "Axyndra-4B-R2: 77.8% Confirmation (933/1,200) & 64.4% Tier 1 — Beats Qwen3-14B-SFT for $0",
        fontsize=20.0, fontweight="bold", color=INK, va="center", ha="left",
    )
    bg.text(
        0.035, 0.892,
        "0.5 × R2-Cat-L050 + 0.5 × R2-CatRLVR (shared R1-Catalyzed ancestor)  ·  Strict post-</think> vLLM greedy eval  ·  Consumer GPUs only",
        fontsize=11.0, color=MUTED, va="center", ha="left",
    )

    # Panel cards
    add_round_card(bg, 0.035, 0.16, 0.435, 0.695)
    add_round_card(bg, 0.495, 0.16, 0.470, 0.695)

    # Left Panel: n=1,200 Math Confirmation (4K + 8K)
    ax_l = fig.add_axes([0.115, 0.275, 0.33, 0.49])
    ax_l.set_facecolor(CARD_BG)
    labels = [
        "Base-4B\n(Qwen3-4B)",
        "R2-STD-L075\n(Std SFT ctrl)",
        "Base-14B\n(3.5× larger)",
        "14B-SFT\n(3.5× larger)",
        "4B-R1-RLVR\n(R1 flagship)",
        "Axyndra-4B-R2\n(Soup ★)",
    ]
    vals = [60.1, 61.7, 64.0, 74.3, 75.7, 77.8]
    raws = ["721", "740", "768", "891", "908", "933"]
    colors = [BASE_GRAY, "#fda4af", SLATE, INDIGO, TEAL, PURPLE]
    y_pos = np.arange(len(labels))
    bars = ax_l.barh(y_pos, vals, height=0.60, color=colors, edgecolor="none", zorder=3)
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels(labels, fontsize=9.3, fontweight="medium", color=INK)
    ax_l.set_xlim(48, 86.5)
    ax_l.xaxis.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1", zorder=0)
    ax_l.set_axisbelow(True)
    for sp in ("top", "right"):
        ax_l.spines[sp].set_visible(False)
    ax_l.tick_params(axis="x", labelsize=8.8, colors=MUTED)
    ax_l.set_xlabel("Combined Accuracy (%, n = 1,200: 4K + 8K)", fontsize=9.0, color=MUTED, labelpad=6)
    for bar, v, r, i in zip(bars, vals, raws, range(len(vals))):
        ax_l.text(
            v + 0.45, bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}% ({r})",
            va="center", ha="left",
            fontsize=9.1 if i == 5 else 8.5,
            fontweight="bold" if i == 5 else "medium",
            color=PURPLE if i == 5 else INK,
        )
    bg.text(0.055, 0.818, "Math Confirmation (n = 1,200: 4,096t + 8,192t)", fontsize=12.5, fontweight="bold", color=INK)
    bg.text(0.055, 0.785, "MATH-500 (500) + AIME 2025 (30) + AIME 2024 (30) + AMC 2023 (40)", fontsize=8.8, color=MUTED)
    # Bottom callout strip inside left card
    add_round_card(bg, 0.055, 0.180, 0.395, 0.056, facecolor="#f5f3ff", edgecolor="#ddd6fe", lw=0.9, radius=0.01)
    bg.text(
        0.2525, 0.214,
        "8K (482/600 = 80.3%): MATH-500 85.2% · AMC23 85.0% · AIME24 46.7% · AIME25 26.7%",
        fontsize=8.0, fontweight="bold", color=PURPLE, ha="center", va="center",
    )
    bg.text(
        0.2525, 0.193,
        "4K (451/600 = 75.2%): MATH-500 81.6% · AMC23 67.5% · AIME24 30.0% · AIME25 23.3%",
        fontsize=7.7, color="#5b21b6", ha="center", va="center",
    )

    # Right Panel: Frozen Tier 1 (n=2,311, 4,096t, thinking=ON)
    ax_r = fig.add_axes([0.535, 0.275, 0.41, 0.49])
    ax_r.set_facecolor(CARD_BG)
    suites = ["Overall\n(2,311)", "GPQA\n(198)", "MMLU-Pro\n(1,000)", "MBPP+\n(378)", "IFEval\n(541)", "HMMT25\n(30)"]
    base_4b = [55.6, 13.1, 47.9, 71.2, 75.6, 0.0]
    r1_rlvr = [62.9, 31.8, 59.8, 72.2, 74.3, 10.0]
    r2_soup = [64.4, 31.8, 61.7, 74.9, 75.1, 10.0]
    r2_l050 = [64.8, 34.3, 62.1, 74.1, 75.8, 6.7]

    x = np.arange(len(suites))
    w = 0.20
    ax_r.bar(x - 1.5 * w, base_4b, width=w, color=BASE_GRAY, label="Base-4B", zorder=3)
    ax_r.bar(x - 0.5 * w, r1_rlvr, width=w, color=TEAL, label="4B-R1-RLVR", zorder=3)
    b_soup = ax_r.bar(x + 0.5 * w, r2_soup, width=w, color=PURPLE, label="Axyndra-4B-R2 ★", zorder=3)
    ax_r.bar(x + 1.5 * w, r2_l050, width=w, color=LAVENDER, label="R2-Cat-L050", zorder=3)

    ax_r.set_xticks(x)
    ax_r.set_xticklabels(suites, fontsize=8.8, fontweight="medium", color=INK)
    ax_r.set_ylim(0, 88)
    ax_r.yaxis.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1", zorder=0)
    ax_r.set_axisbelow(True)
    for sp in ("top", "right"):
        ax_r.spines[sp].set_visible(False)
    ax_r.tick_params(axis="y", labelsize=8.6, colors=MUTED)
    ax_r.set_ylabel("Accuracy (%)", fontsize=9.0, color=MUTED)
    for bar, v in zip(b_soup, r2_soup):
        ax_r.text(
            bar.get_x() + bar.get_width() / 2, v + 2.6 if v in (31.8, 61.7) else v + 1.5,
            f"{v:.1f}", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color=PURPLE,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#ffffff", edgecolor="none", alpha=0.85),
        )
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=8.2)
    bg.text(0.515, 0.818, "Frozen Tier 1 Generalization (n = 2,311, 4,096t)", fontsize=12.5, fontweight="bold", color=INK)
    bg.text(0.515, 0.785, "All suites run with identical thinking=ON vLLM greedy evaluator", fontsize=8.8, color=MUTED)
    add_round_card(bg, 0.515, 0.180, 0.430, 0.056, facecolor=EMERALD_BG, edgecolor="#a7f3d0", lw=0.9, radius=0.01)
    bg.text(
        0.730, 0.214,
        "Axyndra-4B-R2: 1,488/2,311 (64.4%)  ·  New 4B MBPP+ Record (74.9%)  ·  HMMT25 10.0%",
        fontsize=8.0, fontweight="bold", color=EMERALD, ha="center", va="center",
    )
    bg.text(
        0.730, 0.193,
        "R2-Cat-L050: 1,497/2,311 (64.8%)  ·  GPQA 34.3% (2.6× Base)  ·  MMLU-Pro 62.1% (+14.2 pp)",
        fontsize=7.7, color="#047857", ha="center", va="center",
    )

    # Bottom KPI pills
    pills = [
        ("+212 Math / +204 Tier 1", "vs Untouched Qwen3-4B Base", PURPLE),
        ("+42 Math vs 14B-SFT", "Beats 3.5× larger finetuned model", INDIGO),
        ("5.0× Less KL Drift", "0.052 vs 0.258 standard SFT (WT2 16K better!)", EMERALD),
        ("$0.00 Cloud Spend", "RTX 4090 · Spark RTX 3090 · Spark GB10", GOLD),
    ]
    pw = 0.222
    gap = 0.014
    sx = 0.035
    for idx, (title, sub, col) in enumerate(pills):
        px = sx + idx * (pw + gap)
        add_round_card(bg, px, 0.042, pw, 0.088, facecolor=CARD_BG, edgecolor=col, lw=1.4, radius=0.012)
        bg.text(px + pw / 2, 0.098, title, fontsize=11.8, fontweight="bold", color=col, ha="center", va="center")
        bg.text(px + pw / 2, 0.064, sub, fontsize=8.0, color=MUTED, ha="center", va="center")

    save_fig(fig, "axyndra_4b_r2_hero_card.png")


def make_lambda_inverted_u() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), facecolor="#ffffff")
    fig.subplots_adjust(left=0.065, right=0.93, top=0.80, bottom=0.17, wspace=0.34)
    fig.suptitle(
        "Paper #9 Key Findings: Universal λ = 0.75 Optimum & Loss–Capability Dissociation",
        fontsize=14.5, fontweight="bold", color=INK, y=0.95,
    )
    fig.text(
        0.5, 0.892,
        "Catalyzed Finetuning (arXiv:2612.34081) across dense LLM (Qwen3-4B) and sparse FP8 MoE VLM (Qwen4-35B-A3B-FP8)",
        fontsize=10.0, color=MUTED, ha="center",
    )

    # Panel A: Dual-axis inverted-U
    lam_4b = [0.00, 0.50, 0.625, 0.75, 1.00]
    acc_4b = [54.8, 59.0, 63.8, 70.5, 47.6]
    lam_35 = [0.00, 0.50, 0.75, 1.00]
    acc_35 = [35.33, 36.00, 38.33, 35.33]

    l1, = ax1.plot(lam_4b, acc_4b, "-o", color=PURPLE, lw=2.6, ms=7.5, label="Qwen3-4B think_2048 (/210)", zorder=4)
    ax1.axvline(0.75, color=GOLD, linestyle="--", lw=1.5, alpha=0.85, zorder=2)
    ax1.text(0.75, 75.5, "λ = 0.75 ★", color=GOLD, fontsize=8.8, fontweight="bold", ha="center")
    for x, y in zip(lam_4b, acc_4b):
        dy = 2.1 if x == 0.75 else (1.7 if x != 1.00 else -2.9)
        ax1.text(x, y + dy, f"{y:.1f}%", color=PURPLE, fontsize=7.8, fontweight="bold" if x == 0.75 else "medium", ha="center")
    ax1.set_xlabel("Transplant Scale λ", fontsize=10.0, fontweight="medium", color=INK)
    ax1.set_ylabel("Qwen3-4B think_2048 (%)", fontsize=10.0, fontweight="bold", color=PURPLE)
    ax1.set_ylim(42, 78.2)
    ax1.set_xlim(-0.07, 1.09)
    ax1.set_xticks([0.00, 0.25, 0.50, 0.625, 0.75, 1.00])
    ax1.set_xticklabels(["0.00", "0.25", "0.50", "0.625", "0.75", "1.00"], fontsize=8.6)
    ax1.tick_params(axis="y", colors=PURPLE, labelsize=8.8)
    ax1.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1", zorder=0)
    ax1.spines["top"].set_visible(False)

    ax1r = ax1.twinx()
    l2, = ax1r.plot(lam_35, acc_35, "-s", color=TEAL, lw=2.5, ms=7.0, label="Qwen4-35B SSP dev300", zorder=4)
    for x, y in zip(lam_35, acc_35):
        if x == 0.00:
            dx, dy = 0.03, -0.52
        elif x == 0.50:
            dx, dy = 0.00, -0.52
        elif x == 0.75:
            dx, dy = 0.00, -0.56
        else:
            dx, dy = 0.00, 0.36
        ax1r.text(x + dx, y + dy, f"{y:.2f}%", color=TEAL, fontsize=7.6, fontweight="bold" if x == 0.75 else "medium", ha="center")
    ax1r.set_ylabel("Qwen4-35B ScreenSpot-Pro dev300 (%)", fontsize=9.8, fontweight="bold", color=TEAL)
    ax1r.set_ylim(33.2, 40.2)
    ax1r.tick_params(axis="y", colors=TEAL, labelsize=8.8)
    ax1r.spines["top"].set_visible(False)
    ax1.set_title("A. Same λ = 0.75 Peak Across Two Architectures", fontsize=11.0, fontweight="bold", color=INK, pad=10)
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower left", frameon=True, facecolor="#ffffff", edgecolor=BORDER, fontsize=8.0)

    # Panel B: Loss vs Capability Dissociation (bar + KL annotation)
    names = ["R2-STD-L075\n(NLL 1.21 ★)", "R1-Catalyzed\n(NLL 1.64)", "R2-CAT-L075\n(NLL 1.36)", "R2-CatRLVR\n(NLL 1.36)", "R2-Soup ★\n(NLL 1.41)"]
    scores = [740, 885, 899, 902, 933]
    kls = [0.258, 0.000, 0.111, 0.110, 0.052]
    bcols = [ROSE, BASE_GRAY, LAVENDER, TEAL, PURPLE]

    xp = np.arange(len(names))
    bars = ax2.bar(xp, scores, width=0.58, color=bcols, zorder=3)
    ax2.axhline(885, color=SLATE, linestyle=":", lw=1.2, zorder=2)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(names, fontsize=8.3, color=INK)
    ax2.set_ylim(680, 985)
    ax2.set_ylabel("Confirmation Score (out of 1,200)", fontsize=10.0, fontweight="bold", color=INK)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, color="#cbd5e1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. Lowest NLL ≠ Best Reasoning (KL Drift vs R1)", fontsize=11.0, fontweight="bold", color=INK, pad=10)
    for bar, sc, kl, i in zip(bars, scores, kls, range(len(scores))):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, sc + 6,
            f"{sc}/1200\nKL {kl:.3f}",
            ha="center", va="bottom",
            fontsize=7.8,
            fontweight="bold" if i in (0, 4) else "medium",
            color=ROSE if i == 0 else (PURPLE if i == 4 else INK),
        )
    ax2.text(
        0.0, 700, "−145 collapse\ndespite lowest NLL!",
        fontsize=7.4, color=ROSE, fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff1f2", edgecolor="#fecdd3", lw=0.8),
    )

    save_fig(fig, "paper9_lambda_inverted_u.png")


def make_pareto_frontier() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.8), facecolor="#ffffff")
    fig.subplots_adjust(left=0.09, right=0.95, top=0.82, bottom=0.14)

    pts = [
        ("R1-Catalyzed", 0.0000, 62.66, 885, 18.62, SLATE, (12, -16), 190),
        ("R2-CAT-L050", 0.0226, 64.78, None, 18.49, LAVENDER, (12, 8), 230),
        ("R2-Soup ★", 0.0517, 64.39, 933, 18.51, PURPLE, (14, -2), 420),
        ("R2-CatRLVR", 0.1099, 63.96, 902, 18.54, TEAL, (12, 8), 310),
        ("R2-CAT-L075", 0.1106, 63.69, 899, 18.57, INDIGO, (12, -18), 260),
        ("R2-STD-L075", 0.2576, 62.09, 740, 15.57, ROSE, (-88, 12), 200),
    ]

    for name, kl, t1, math1200, wt2, col, (dx, dy), sz in pts:
        marker = "*" if "Soup" in name else "o"
        ax.scatter(kl, t1, s=sz, color=col, marker=marker, edgecolor="#ffffff", linewidth=1.6, zorder=4)
        m_txt = f"{math1200}/1200" if math1200 is not None else "n=1200 running"
        ax.annotate(
            f"{name}\n{t1:.1f}% Tier 1 | {m_txt}\nWT2 16K: {wt2:.2f}",
            xy=(kl, t1), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.2, fontweight="bold" if "Soup" in name else "medium",
            color=col if "Soup" in name or "STD" in name else INK,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#f5f3ff" if "Soup" in name else "#f8fafc",
                      edgecolor=col if "Soup" in name else BORDER, lw=0.9),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8),
            zorder=5,
        )

    # Shaded sweet spot region
    ax.axvspan(-0.015, 0.08, color=EMERALD, alpha=0.06, zorder=0)
    ax.text(0.032, 61.56, "Low-Drift Sweet Spot (KL < 0.08)", fontsize=8.4, color=EMERALD, fontweight="bold", ha="center")

    ax.set_xlim(-0.015, 0.285)
    ax.set_ylim(61.4, 65.65)
    ax.set_xlabel("Held-Out Chat Drift: mean KL vs R1-Catalyzed (← Lower is Safer)", fontsize=10.2, fontweight="bold", color=INK)
    ax.set_ylabel("Frozen Tier 1 Accuracy (%, n = 2,311)", fontsize=10.2, fontweight="bold", color=INK)
    ax.grid(True, linestyle="--", alpha=0.40, color="#cbd5e1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.suptitle(
        "Axyndra Round-2 Pareto Frontier: Retention Drift vs Generalization (Tier 1 & Math)",
        fontsize=13.8, fontweight="bold", color=INK, y=0.94,
    )
    fig.text(
        0.5, 0.88,
        "Exact same R1-Catalyzed base, 8-probe chat KL, WT2-16K PPL, and greedy vLLM Tier 1 harness",
        fontsize=9.6, color=MUTED, ha="center",
    )

    save_fig(fig, "paper9_r2_pareto_frontier.png")


if __name__ == "__main__":
    make_hero_card()
    make_lambda_inverted_u()
    make_pareto_frontier()
