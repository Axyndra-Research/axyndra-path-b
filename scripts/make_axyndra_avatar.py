"""Generate a crisp 1024x1024 geometric prism-'A' avatar logo for Axyndra Research."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon


def build_avatar(out_dirs: list[Path]) -> None:
    fig = plt.figure(figsize=(4, 4), dpi=256)  # 4 * 256 = 1024x1024 px exact
    ax = fig.add_axes([0, 0, 1, 1], frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle radial dark-slate -> deep-indigo backdrop
    yy, xx = np.mgrid[0:512, 0:512] / 511.0
    dist = np.sqrt((xx - 0.5) ** 2 + (yy - 0.56) ** 2)
    r = np.clip(0.059 + 0.06 * (1 - dist * 1.4), 0.04, 0.14)
    g = np.clip(0.090 + 0.03 * (1 - dist * 1.4), 0.05, 0.14)
    b = np.clip(0.165 + 0.15 * (1 - dist * 1.3), 0.12, 0.34)
    rgb = np.stack([r, g, b], axis=-1)
    ax.imshow(rgb, extent=[0, 1, 0, 1], origin="lower", aspect="auto", zorder=0)

    # Outer subtle orbital ring
    th = np.linspace(0, 2 * np.pi, 300)
    ax.plot(0.5 + 0.39 * np.cos(th), 0.5 + 0.39 * np.sin(th), color="#7c3aed", lw=2.2, alpha=0.32, zorder=1)

    # Left wing of geometric prism 'A' (electric violet)
    left_leg = Polygon(
        [(0.50, 0.80), (0.415, 0.80), (0.215, 0.24), (0.318, 0.24), (0.460, 0.65)],
        closed=True, facecolor="#8b5cf6", edgecolor="none", zorder=3,
    )
    ax.add_patch(left_leg)

    # Right wing of geometric prism 'A' (vivid cyan-blue)
    right_leg = Polygon(
        [(0.50, 0.80), (0.585, 0.80), (0.785, 0.24), (0.682, 0.24), (0.540, 0.65)],
        closed=True, facecolor="#38bdf8", edgecolor="none", zorder=3,
    )
    ax.add_patch(right_leg)

    # Inner apex highlight facet
    apex = Polygon(
        [(0.50, 0.80), (0.456, 0.64), (0.50, 0.57), (0.544, 0.64)],
        closed=True, facecolor="#e0f2fe", edgecolor="none", alpha=0.92, zorder=4,
    )
    ax.add_patch(apex)

    # Crossbar (clean gradient-like split bar: violet -> cyan)
    cb_l = Polygon(
        [(0.345, 0.39), (0.50, 0.39), (0.50, 0.455), (0.370, 0.455)],
        closed=True, facecolor="#a78bfa", edgecolor="none", zorder=4,
    )
    cb_r = Polygon(
        [(0.50, 0.39), (0.655, 0.39), (0.630, 0.455), (0.50, 0.455)],
        closed=True, facecolor="#67e8f9", edgecolor="none", zorder=4,
    )
    ax.add_patch(cb_l)
    ax.add_patch(cb_r)

    # Central glowing diamond node (scientific precision accent)
    node = Polygon(
        [(0.50, 0.478), (0.534, 0.4225), (0.50, 0.367), (0.466, 0.4225)],
        closed=True, facecolor="#ffffff", edgecolor="#0f172a", lw=1.2, zorder=5,
    )
    ax.add_patch(node)

    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        p = d / "axyndra_hf_avatar.png"
        fig.savefig(p, dpi=256)
        print(f"[SAVED] {p} ({p.stat().st_size:,} bytes)")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-dir", default="")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out_dirs = [root / "figures"]
    if args.extra_dir:
        out_dirs.append(Path(args.extra_dir))
    build_avatar(out_dirs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
