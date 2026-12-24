"""Generate two 16:9 scroll-stopping launch highlight cards for Axyndra Path B (300 DPI).

All numbers come verbatim from verified immutable JSON files in results/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "text.color": "#0f172a",
})

# Cohesive publication + social-card palette
BG = "#f8fafc"
CARD_BG = "#ffffff"
BORDER = "#e2e8f0"
INK = "#0f172a"
MUTED = "#64748b"
BASE_GRAY = "#cbd5e1"
PURPLE = "#7c3aed"
LAVENDER = "#a78bfa"
TEAL = "#0d9488"
INDIGO = "#4f46e5"
EMERALD = "#059669"
EMERALD_BG = "#ecfdf5"
GOLD = "#d97706"
GOLD_LIGHT = "#fef3c7"


def add_round_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = CARD_BG,
    edgecolor: str = BORDER,
    lw: float = 1.1,
    radius: float = 0.018,
    zorder: int = 1,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        transform=ax.transAxes,
        clip_on=False,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def save_fig(fig: plt.Figure, filename: str, out_dirs: list[Path]) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        p = d / filename
        fig.savefig(p, dpi=300, facecolor="#ffffff")
        print(f"[SAVED] {p} ({p.stat().st_size:,} bytes)")
    plt.close(fig)


def make_hero_card(out_dirs: list[Path]) -> None:
    fig = plt.figure(figsize=(16, 9))
    # Full-canvas light backdrop using an overlay axes
    bg = fig.add_axes([0, 0, 1, 1], frameon=False)
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")
    bg.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=BG, zorder=0))

    # Top accent bar
    bg.add_patch(plt.Rectangle((0, 0.988), 1, 0.012, facecolor=PURPLE, zorder=2))

    # Header
    bg.text(
        0.04, 0.935,
        "Axyndra-4B-R1: A 4B Model That Beats Qwen3-14B — Trained for $0 on Home GPUs",
        fontsize=21.5, fontweight="bold", color=INK, va="center", ha="left",
    )
    bg.text(
        0.04, 0.892,
        "Single checkpoint (axyndra1/Axyndra-4B-R1)  ·  4,800 verified concise traces + 120 RLVR updates  ·  Strict post-</think> vLLM greedy eval",
        fontsize=11.5, color=MUTED, va="center", ha="left",
    )

    # Top 4 KPI Cards
    kpis = [
        ("2.4×", "AIME 2025 (8192)", "16.7% → 40.0%  (+23.3 pp)", PURPLE),
        ("2.1×", "AIME 2024 (8192)", "23.3% → 50.0%  (+26.7 pp)", INDIGO),
        ("−35.8%", "MATH-500 Tokens", "4,156 → 2,670 tok (faster)", TEAL),
        ("−22.4%", "WikiText-2 PPL", "25.53 → 19.82  (zero forgetting)", EMERALD),
    ]
    cw, ch, gap, x0, y0 = 0.215, 0.115, 0.02, 0.04, 0.742
    for i, (big, label, sub, acc) in enumerate(kpis):
        cx = x0 + i * (cw + gap)
        add_round_card(bg, cx, y0, cw, ch, facecolor=CARD_BG, edgecolor=BORDER, lw=1.1, radius=0.012, zorder=2)
        bg.add_patch(plt.Rectangle((cx + 0.012, y0 + ch - 0.010), cw - 0.024, 0.007, facecolor=acc, zorder=3))
        bg.text(cx + 0.018, y0 + 0.068, big, fontsize=23, fontweight="bold", color=acc, va="center", ha="left", zorder=4)
        bg.text(cx + 0.018, y0 + 0.036, label, fontsize=10.5, fontweight="bold", color=INK, va="center", ha="left", zorder=4)
        bg.text(cx + 0.018, y0 + 0.014, sub, fontsize=9.2, color=MUTED, va="center", ha="left", zorder=4)

    # Card frames for Main Left & Right Panels
    add_round_card(bg, 0.04, 0.09, 0.565, 0.618, radius=0.014, zorder=1)
    add_round_card(bg, 0.625, 0.09, 0.335, 0.618, radius=0.014, zorder=1)

    bg.text(0.062, 0.672, "Single-Model Jump vs. Base 4B & Untouched 14B (3.5× Larger)", fontsize=13.5, fontweight="bold", color=INK, va="center", zorder=3)
    bg.text(0.062, 0.640, "Axyndra-4B-R1 beats untouched Qwen3-14B on all 7/7 benchmarks shown below", fontsize=9.8, color=MUTED, va="center", zorder=3)

    bg.text(0.646, 0.672, "Faster AND Smarter (Pareto Shift)", fontsize=13.5, fontweight="bold", color=INK, va="center", zorder=3)
    bg.text(0.646, 0.640, "Olympiad /100 vs. mean MATH-500 (8192) tokens", fontsize=9.8, color=MUTED, va="center", zorder=3)

    # ---- LEFT PANEL: Horizontal Jump Chart ----
    rows = [
        ("AIME 2024 (8192)", 23.3, 36.7, 50.0, "+26.7 pp"),
        ("AMC 2023 (4096)",  32.5, 35.0, 57.5, "+25.0 pp"),
        ("AIME 2025 (8192)", 16.7, 23.3, 40.0, "+23.3 pp"),
        ("HumanEval (2048)", 57.1, 48.6, 80.0, "+22.9 pp"),
        ("MATH-500 (4096)",  55.2, 59.6, 77.2, "+22.0 pp"),
        ("AMC 2023 (8192)",  62.5, 62.5, 77.5, "+15.0 pp"),
        ("MATH-500 (8192)",  79.0, 82.4, 86.2, "+7.2 pp"),
    ]
    ax_l = fig.add_axes([0.165, 0.16, 0.345, 0.445])
    ax_l.set_facecolor(CARD_BG)
    n = len(rows)
    ys = np.arange(n)[::-1]
    bh = 0.34

    for y, (lbl, b4, b14, ours, delta) in zip(ys, rows):
        # Base 4B bar (lower thin gray)
        ax_l.barh(y - 0.18, b4, height=bh * 0.88, color=BASE_GRAY, edgecolor="none", zorder=2)
        # Ours 4B bar (upper vivid purple)
        ax_l.barh(y + 0.18, ours, height=bh * 0.96, color=PURPLE, edgecolor="none", zorder=3)
        # Base 14B gold diamond marker across row
        ax_l.plot([b14, b14], [y - 0.34, y + 0.34], color=GOLD, linewidth=2.0, linestyle="-", alpha=0.9, zorder=4)
        ax_l.scatter([b14], [y + 0.34], marker="D", s=34, color=GOLD, edgecolor="#ffffff", linewidth=0.6, zorder=5)

        # Value labels (white halo on Base 4B so gold 14B marker never crosses text)
        ax_l.text(
            b4 + 1.2, y - 0.18, f"{b4:.1f}%", va="center", ha="left", fontsize=8.5, color=MUTED, zorder=6,
            bbox=dict(boxstyle="square,pad=0.08", facecolor="#ffffff", edgecolor="none", alpha=0.92),
        )
        ax_l.text(ours + 1.2, y + 0.18, f"{ours:.1f}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color=INK, zorder=6)

        # Emerald delta pill aligned right
        ax_l.text(
            110.5, y + 0.01, delta,
            va="center", ha="center", fontsize=8.6, fontweight="bold", color=EMERALD,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=EMERALD_BG, edgecolor="#a7f3d0", linewidth=0.8),
            clip_on=False,
        )

    ax_l.set_yticks(ys)
    ax_l.set_yticklabels([r[0] for r in rows], fontsize=10.2, fontweight="bold", color=INK)
    ax_l.set_xlim(0, 100)
    ax_l.set_xticks([0, 25, 50, 75, 100])
    ax_l.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9.0, color=MUTED)
    ax_l.tick_params(axis="both", length=0, pad=6)
    ax_l.xaxis.grid(True, linestyle="--", linewidth=0.6, color="#e2e8f0", zorder=1)
    for sp in ("top", "right", "left", "bottom"):
        ax_l.spines[sp].set_visible(False)

    # Left panel legend below x-axis
    ax_l.plot([], [], color=PURPLE, lw=7, label="Axyndra-4B-R1 (Ours)")
    ax_l.plot([], [], color=BASE_GRAY, lw=7, label="Base Qwen3-4B")
    ax_l.plot([], [], color=GOLD, marker="D", markersize=6, lw=2, label="Base Qwen3-14B (3.5× ref)")
    ax_l.legend(
        loc="upper center", bbox_to_anchor=(0.56, -0.09), ncol=3, frameon=False,
        fontsize=9.0, handlelength=1.4, columnspacing=1.5,
    )

    # ---- RIGHT PANEL: Pareto Frontier Scatter ----
    ax_r = fig.add_axes([0.668, 0.19, 0.272, 0.41])
    ax_r.set_facecolor(CARD_BG)
    # Highlight top-left "Fast & Frontier" corner
    ax_r.add_patch(plt.Rectangle((2300, 50), 900, 15, facecolor=EMERALD_BG, edgecolor="none", alpha=0.65, zorder=0))
    ax_r.text(2345, 63.3, "FAST & FRONTIER", fontsize=8.0, fontweight="bold", color=EMERALD, alpha=0.9)

    pts = [
        ("Base Qwen3-4B",        4156, 37, "#94a3b8", "o", 120, (-8, -16), "right"),
        ("Base Qwen3-14B (3.5×)", 3940, 43, GOLD,      "s", 115, (-8, 10),  "right"),
        ("4B-RLVR (Flagship)",   2670, 58, PURPLE,    "*", 310, (4, -52),  "center"),
        ("4B-Catalyzed",         2741, 59, LAVENDER,  "D", 105, (12, 12),  "left"),
        ("4B-CatRLVR",           2724, 58, TEAL,      "o", 105, (-12, -2), "right"),
        ("14B-R1 (SFT)",         2844, 56, INDIGO,    "^", 125, (12, -2),  "left"),
    ]

    # Dashed arrow from Base 4B -> 4B-RLVR
    arr = FancyArrowPatch(
        (4110, 38.1), (2715, 57.3),
        connectionstyle="arc3,rad=0.14",
        arrowstyle="-|>,head_length=6,head_width=3.5",
        linestyle="--", linewidth=1.3, color=PURPLE, alpha=0.55, zorder=2,
    )
    ax_r.add_patch(arr)
    ax_r.text(3580, 52.8, "−35.8% tok\n+21 pts", fontsize=8.2, fontweight="bold", color=PURPLE, ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#f5f3ff", edgecolor="#ddd6fe", linewidth=0.7))

    for name, tx, oy, col, mk, sz, (dx, dy), ha in pts:
        ax_r.scatter([tx], [oy], color=col, marker=mk, s=sz, edgecolor="#ffffff", linewidth=1.0, zorder=5)
        ap_kw = dict(arrowstyle="-", color="#94a3b8", lw=0.7) if name == "4B-RLVR (Flagship)" else None
        ax_r.annotate(
            name, (tx, oy), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.1, fontweight="bold" if "Flagship" in name else "normal",
            color=INK, ha=ha, va="center", zorder=6, arrowprops=ap_kw,
        )

    ax_r.set_xlim(2300, 4400)
    ax_r.set_ylim(31, 65)
    ax_r.set_xticks([2500, 3000, 3500, 4000])
    ax_r.set_xticklabels(["2.5k", "3.0k", "3.5k", "4.0k"], fontsize=9.0, color=MUTED)
    ax_r.set_yticks([35, 45, 55, 65])
    ax_r.tick_params(axis="both", labelsize=9.0, colors=MUTED, length=0, pad=5)
    ax_r.set_xlabel("Mean MATH-500 (8192) Tokens   ← Faster / Cheaper", fontsize=9.3, color=MUTED, labelpad=8)
    ax_r.set_ylabel("Olympiad Score (/100)", fontsize=9.3, color=MUTED, labelpad=4)
    ax_r.grid(True, linestyle="--", linewidth=0.6, color="#e2e8f0", zorder=1)
    for sp in ("top", "right"):
        ax_r.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_r.spines[sp].set_color(BORDER)

    # Footer
    bg.text(
        0.5, 0.042,
        "Axyndra Research  ·  Paper #8 (DOI: 10.5281/zenodo.25585237)  ·  github.com/Axyndra-Research/axyndra-path-b  ·  huggingface.co/axyndra1  ·  $0.00 Cloud Spend",
        fontsize=9.6, color=MUTED, ha="center", va="center",
    )

    save_fig(fig, "axyndra_4b_hero_launch_card.png", out_dirs)


def make_catalyzed_card(out_dirs: list[Path]) -> None:
    fig = plt.figure(figsize=(16, 9))
    bg = fig.add_axes([0, 0, 1, 1], frameon=False)
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")
    bg.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=BG, zorder=0))
    bg.add_patch(plt.Rectangle((0, 0.988), 1, 0.012, facecolor=EMERALD, zorder=2))

    # Header
    bg.text(
        0.04, 0.933,
        "Catalyzed Finetuning (arXiv:2612.34081): +20.0 pp AIME 2024 on Identical Data",
        fontsize=21.0, fontweight="bold", color=INK, va="center", ha="left",
    )
    bg.text(
        0.04, 0.890,
        "Controlled 2×2 ablation on the exact same 4,800 concise R1 traces (seed=20261222, 300 steps)  ·  Zero Anchor-KL needed for peak Olympiad plasticity",
        fontsize=11.2, color=MUTED, va="center", ha="left",
    )

    # Left & Right Card Containers
    add_round_card(bg, 0.04, 0.10, 0.465, 0.74, radius=0.015, zorder=1)
    bg.text(0.064, 0.802, "Matched 4,800-Trace Step-Up (confirm_think_8192)", fontsize=13.5, fontweight="bold", color=INK, va="center", zorder=3)
    bg.text(0.064, 0.768, "Same base model, same data, same seed, same LR — only the training method changed", fontsize=9.5, color=MUTED, va="center", zorder=3)

    # ---- LEFT: Matched 3-Stage Step-Up Chart ----
    ax = fig.add_axes([0.088, 0.21, 0.388, 0.51])
    ax.set_facecolor(CARD_BG)
    x = np.array([0, 1.35])  # Group 0: AIME 2024, Group 1: Olympiad /100
    w = 0.28
    base_vals = [23.3, 37.0]
    anc_vals  = [33.3, 51.0]
    cat_vals  = [53.3, 59.0]

    b1 = ax.bar(x - w - 0.03, base_vals, width=w, color=BASE_GRAY, label="Base Qwen3-4B", zorder=3)
    b2 = ax.bar(x,            anc_vals,  width=w, color=INDIGO,    label="Anchor-KL SFT (4.8k traces)", zorder=3)
    b3 = ax.bar(x + w + 0.03, cat_vals,  width=w, color=EMERALD,   label="Catalyzed SFT (same 4.8k, 0 RLVR, 0 KL)", zorder=3)

    for bars, fw in [(b1, "normal"), (b2, "normal"), (b3, "bold")]:
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.4, f"{v:.1f}" if v != int(v) else f"{v:.0f}",
                    ha="center", va="bottom", fontsize=10.5, fontweight=fw, color=INK)

    # Curved callout arrow on AIME 2024: Anchor-KL (33.3) -> Catalyzed bar edge (53.3) without touching text
    arr1 = FancyArrowPatch(
        (-0.02, 39.0), (w - 0.11, 51.5),
        connectionstyle="arc3,rad=-0.26",
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        color=EMERALD, linewidth=2.0, zorder=6,
    )
    ax.add_patch(arr1)
    ax.text(
        0.04, 64.5, "+20.0 pp purely\nfrom catalyst!",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=EMERALD_BG, edgecolor="#6ee7b7", linewidth=0.9),
    )

    # Subtle plasticity callout on Olympiad
    ax.text(
        1.35 + w + 0.03, 66.2, "+8 pts\n1.66× plasticity",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=EMERALD_BG, edgecolor="#a7f3d0", linewidth=0.8),
    )

    ax.set_ylim(0, 74)
    ax.set_xticks(x)
    ax.set_xticklabels(["AIME 2024 (%)", "Olympiad Score (/100)"], fontsize=11.0, fontweight="bold", color=INK)
    ax.set_yticks([0, 20, 40, 60])
    ax.tick_params(axis="both", length=0, pad=8, labelsize=9.5, colors=MUTED)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#e2e8f0", zorder=1)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.095), ncol=1, frameon=False, fontsize=9.6, handlelength=1.8)

    # ---- RIGHT: 2x2 Specialist Variant Record Cards ----
    bg.text(0.535, 0.802, "Four Shipped Path B Champions (huggingface.co/axyndra1)", fontsize=13.5, fontweight="bold", color=INK, va="center", zorder=3)
    bg.text(0.535, 0.768, "Each checkpoint excels at a distinct consumer-hardware operating point", fontsize=9.5, color=MUTED, va="center", zorder=3)

    cards = [
        (
            "Axyndra-4B-R1  (4B-RLVR)", "FLAGSHIP OVERALL", PURPLE,
            [
                ("908 / 1200", "Highest total score (4096+8192)"),
                ("40.0%", "AIME 2025 (8192) — 2.4× Base"),
                ("86.2%", "MATH-500 (8192) · 2,670 tok"),
                ("19.82", "WT2 PPL (−22.4% vs. Base 25.53)"),
            ],
        ),
        (
            "Axyndra-4B-R1-Catalyzed", "8192 OLYMPIAD RECORD", EMERALD,
            [
                ("53.3%", "AIME 2024 (8192) — all-time 4B"),
                ("59 / 100", "Olympiad (8192) — all-time 4B"),
                ("0 RLVR", "Pure Catalyzed SFT, 0 Anchor-KL"),
                ("1.66×", "Weight plasticity vs. Anchor-KL"),
            ],
        ),
        (
            "Axyndra-4B-R1-CatRLVR", "4096 CLIFF BREAKER", TEAL,
            [
                ("26.7%", "AIME 2024 @ 4096 (vs. 0.0% Base)"),
                ("36 / 100", "Olympiad @ 4096 — tied 4B record"),
                ("85.0%", "AMC 2023 @ 8192 — tied 4B record"),
                ("2.37→2.36", "Chat NLL improved during RLVR"),
            ],
        ),
        (
            "4B-Soup  &  Axyndra-14B-R1", "CODE & SCALE-UP", INDIGO,
            [
                ("85.7%", "4B-Soup HumanEval @ 2048 (30/35)"),
                ("38 / 500", "4B-Soup lowest 8192 MATH truncs"),
                ("86.8%", "14B-R1 MATH-500 (8192, −28% tok)"),
                ("13.74", "14B-R1 WT2 PPL (−12.5%, 8/8 wins)"),
            ],
        ),
    ]

    mw, mh, mgx, mgy = 0.212, 0.295, 0.018, 0.028
    mx0, my0 = 0.530, 0.130
    positions = [
        (mx0, my0 + mh + mgy),
        (mx0 + mw + mgx, my0 + mh + mgy),
        (mx0, my0),
        (mx0 + mw + mgx, my0),
    ]

    for (cx, cy), (title, badge, acc, stats) in zip(positions, cards):
        add_round_card(bg, cx, cy, mw, mh, facecolor=CARD_BG, edgecolor=BORDER, lw=1.15, radius=0.014, zorder=2)
        bg.add_patch(plt.Rectangle((cx + 0.014, cy + mh - 0.010), mw - 0.028, 0.007, facecolor=acc, zorder=3))
        bg.text(cx + 0.014, cy + mh - 0.036, badge, fontsize=8.0, fontweight="bold", color=acc, va="center", ha="left", zorder=4)
        bg.text(cx + 0.014, cy + mh - 0.068, title, fontsize=11.0, fontweight="bold", color=INK, va="center", ha="left", zorder=4)
        bg.plot([cx + 0.014, cx + mw - 0.014], [cy + mh - 0.091, cy + mh - 0.091], color="#f1f5f9", linewidth=1.1, zorder=3)
        for j, (metric, desc) in enumerate(stats):
            sy = cy + mh - 0.123 - j * 0.044
            bg.text(cx + 0.014, sy, metric, fontsize=11.0, fontweight="bold", color=INK, va="center", ha="left", zorder=4)
            bg.text(cx + 0.077, sy, desc, fontsize=7.9, color=MUTED, va="center", ha="left", zorder=4)

    # Honest note pill bottom-left inside canvas
    add_round_card(bg, 0.04, 0.025, 0.92, 0.045, facecolor="#ffffff", edgecolor=BORDER, lw=0.9, radius=0.008, zorder=1)
    bg.text(
        0.5, 0.0475,
        "Honest boundaries preserved:  Qwen4-35B-A3B-FP8 off-policy R1 SFT regresses Olympiad slightly while improving PPL/MBPP  ·  ARC-AGI-1 dev 0/16 exact (+12.4 pp cell acc)  ·  Paper #8: doi.org/10.5281/zenodo.25585237",
        fontsize=8.9, color=MUTED, ha="center", va="center", zorder=3,
    )

    save_fig(fig, "axyndra_catalyzed_breakthrough_card.png", out_dirs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-dir", default="")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out_dirs = [root / "figures"]
    if args.extra_dir:
        out_dirs.append(Path(args.extra_dir))
    make_hero_card(out_dirs)
    make_catalyzed_card(out_dirs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
