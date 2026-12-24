"""Generate Qwen-style multi-panel benchmark bar charts for Axyndra Path B (300 DPI).

Outputs PNGs to both:
  - <repo>/figures/
  - Optional --extra-dir (e.g. artifact directory for inline preview)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# Clean publication styling matching the multi-panel pastel reference
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "axes.edgecolor": "none",
    "text.color": "#111111",
})

PALETTE_4B = [
    ("Axyndra-4B-R1 (RLVR)", "#a882cc"),
    ("Axyndra-4B-R1-CatRLVR", "#d2bce3"),
    ("Axyndra-4B-R1-Catalyzed", "#cbb5ae"),
    ("Axyndra-4B-R1-Soup", "#9fc2de"),
    ("Base Qwen3-14B (3.5× ref)", "#e0dea4"),
    ("Base Qwen3-4B", "#c8c8c8"),
]

PALETTE_14B = [
    ("Axyndra-14B-R1 (SFT)", "#a882cc"),
    ("Base Qwen3-14B", "#c8c8c8"),
]

PALETTE_35B = [
    ("Axyndra-35B-A3B-R1-LoRA", "#a882cc"),
    ("Base Qwen4-35B-A3B-FP8", "#c8c8c8"),
]


def draw_panel(
    ax: plt.Axes,
    title: str,
    subtitle: str,
    values: list[float],
    colors: list[str],
    fmt: str = "{:.1f}",
    bar_width: float = 0.72,
    label_size: float = 9.0,
) -> None:
    n = len(values)
    x = np.arange(n)
    bars = ax.bar(x, values, width=bar_width, color=colors, edgecolor="none", zorder=3)

    ymax = max(values) if max(values) > 0 else 10.0
    ax.set_ylim(0, ymax * 1.18)

    # Clean integer-friendly y ticks (4–5 ticks, subtle gray, no tick marks)
    step = 20 if ymax >= 55 else (10 if ymax >= 25 else (5 if ymax >= 10 else 2))
    ticks = np.arange(0, ymax * 1.04 + 0.001, step)
    ax.set_yticks(ticks)
    ax.tick_params(axis="y", colors="#777777", labelsize=9.0, length=0, pad=6)
    ax.set_xticks([])
    ax.grid(False)
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(False)

    # Subtle x-axis margins so outer bars breathe nicely
    ax.set_xlim(-0.62, n - 0.38)

    # Bold left-aligned title + muted subtitle
    ax.text(
        0.0,
        1.14,
        title,
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#111111",
        ha="left",
        va="bottom",
    )
    ax.text(
        0.0,
        1.04,
        subtitle,
        transform=ax.transAxes,
        fontsize=9.3,
        color="#777777",
        ha="left",
        va="bottom",
    )

    for b, val in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            val + ymax * 0.022,
            fmt.format(val),
            ha="center",
            va="bottom",
            fontsize=label_size,
            color="#111111",
        )


def save_fig(fig: plt.Figure, filename: str, out_dirs: list[Path]) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        p = d / filename
        fig.savefig(p, dpi=300, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.28)
        print(f"[SAVED] {p} ({p.stat().st_size:,} bytes)")
    plt.close(fig)


def make_4b_chart(out_dirs: list[Path]) -> None:
    panels = [
        ("MATH-500 (8192)", "Full competition math (n=500)", [86.2, 85.0, 85.6, 86.0, 82.4, 79.0]),
        ("AIME 2025 (8192)", "Olympiad math (n=30)", [40.0, 33.3, 33.3, 30.0, 23.3, 16.7]),
        ("AIME 2024 (8192)", "Olympiad math (n=30)", [50.0, 46.7, 53.3, 50.0, 36.7, 23.3]),
        ("AMC 2023 (8192)", "Competition math (n=40)", [77.5, 85.0, 82.5, 82.5, 62.5, 62.5]),
        ("MATH-500 (4096)", "Consumer token budget (n=500)", [77.2, 77.4, 74.2, 77.0, 59.6, 55.2]),
        ("AIME 2024 (4096)", "Overthinking cliff test (n=30)", [16.7, 26.7, 16.7, 16.7, 3.3, 0.0]),
        ("AMC 2023 (4096)", "Consumer token budget (n=40)", [57.5, 57.5, 45.0, 60.0, 35.0, 32.5]),
        ("HumanEval (2048)", "Tight-budget thinking code (n=35)", [80.0, 71.4, 74.3, 85.7, 48.6, 57.1]),
    ]
    colors = [c for _, c in PALETTE_4B]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6))
    for ax, (title, sub, vals) in zip(axes.flat, panels):
        draw_panel(ax, title, sub, vals, colors, fmt="{:.1f}", bar_width=0.76, label_size=8.6)

    handles = [Patch(facecolor=c, edgecolor="none", label=lbl) for lbl, c in PALETTE_4B]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=10.5,
        handlelength=1.8,
        handleheight=0.95,
        columnspacing=2.2,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.14, wspace=0.22, hspace=0.45)
    save_fig(fig, "axyndra_4b_family_vs_base.png", out_dirs)


def make_14b_chart(out_dirs: list[Path]) -> None:
    panels = [
        ("MATH-500 (8192)", "Full competition math (n=500)", [86.8, 82.4]),
        ("AIME 2025 (8192)", "Olympiad math (n=30)", [33.3, 23.3]),
        ("AIME 2024 (8192)", "Olympiad math (n=30)", [40.0, 36.7]),
        ("AMC 2023 (8192)", "Competition math (n=40)", [85.0, 62.5]),
        ("MATH-500 (4096)", "Consumer token budget (n=500)", [75.0, 59.6]),
        ("AIME 2025 (4096)", "Overthinking cliff test (n=30)", [13.3, 0.0]),
        ("AIME 2024 (4096)", "Overthinking cliff test (n=30)", [10.0, 3.3]),
        ("AMC 2023 (4096)", "Consumer token budget (n=40)", [47.5, 35.0]),
    ]
    colors = [c for _, c in PALETTE_14B]
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.2))
    for ax, (title, sub, vals) in zip(axes.flat, panels):
        draw_panel(ax, title, sub, vals, colors, fmt="{:.1f}", bar_width=0.56, label_size=10.5)

    handles = [Patch(facecolor=c, edgecolor="none", label=lbl) for lbl, c in PALETTE_14B]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=11.0,
        handlelength=1.8,
        handleheight=0.95,
        columnspacing=2.6,
        bbox_to_anchor=(0.5, 0.00),
    )
    fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.12, wspace=0.24, hspace=0.45)
    save_fig(fig, "axyndra_14b_vs_base.png", out_dirs)


def make_35b_chart(out_dirs: list[Path]) -> None:
    panels = [
        ("MATH-500 Dev (2048)", "Tight thinking budget (n=30)", [80.0, 76.7], "{:.1f}"),
        ("MBPP (2048)", "Python code synthesis (n=25)", [96.0, 92.0], "{:.1f}"),
        ("HumanEval (2048)", "Python code synthesis (n=35)", [97.1, 97.1], "{:.1f}"),
        ("MATH-500 Dev (4096)", "Regime boundary check (n=30)", [83.3, 86.7], "{:.1f}"),
        ("AIME 2024 (4096)", "Regime boundary check (n=30)", [56.7, 66.7], "{:.1f}"),
        ("WikiText-2 PPL (↓)", "Lower is better (4096 tok)", [11.35, 12.21], "{:.2f}"),
    ]
    colors = [c for _, c in PALETTE_35B]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.9))
    for ax, (title, sub, vals, fmt) in zip(axes.flat, panels):
        draw_panel(ax, title, sub, vals, colors, fmt=fmt, bar_width=0.54, label_size=10.5)

    handles = [Patch(facecolor=c, edgecolor="none", label=lbl) for lbl, c in PALETTE_35B]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=11.0,
        handlelength=1.8,
        handleheight=0.95,
        columnspacing=2.6,
        bbox_to_anchor=(0.5, 0.00),
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.88, bottom=0.12, wspace=0.26, hspace=0.45)
    save_fig(fig, "axyndra_35b_vs_base.png", out_dirs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-dir", default="")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out_dirs = [root / "figures"]
    if args.extra_dir:
        out_dirs.append(Path(args.extra_dir))
    make_4b_chart(out_dirs)
    make_14b_chart(out_dirs)
    make_35b_chart(out_dirs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
