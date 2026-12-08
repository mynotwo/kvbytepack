#!/usr/bin/env python3
"""Generate publication-grade vector figures for KVBytePack technical report."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

INK = "#1E293B"
SLATE = "#64748B"
LIGHT_SLATE = "#CBD5E1"
GRID = "#E2E8F0"
BG_SOFT = "#F8FAFC"
TEAL = "#0F766E"
TEAL_TINT = "#F0FDFA"
COBALT = "#2563EB"
TERRA = "#D95F3B"
TERRA_TINT = "#FFF7ED"
AMBER_TINT = "#FFFBEB"

# Sorted descending by monthly spend waste (@ 5,000 req/day)
BUG_ROWS = [
    ("agno-agi/agno#9094 (8t, sonnet-4)", 0.00, 85.71, 1073.14),
    ("Urcra/silt#562 (8t, sonnet-4)", 0.00, 85.63, 841.79),
    ("solidcraft#26168 (8t, sonnet-4)", 0.00, 86.88, 810.86),
    ("vercel/ai#25698 (6t, gpt-4o)", 45.75, 75.81, 257.84),
    ("yc-software/qm#4327 (8t, sonnet-4)", 73.29, 79.28, 65.96),
    ("llama.cpp#33934 (8t, qwen3-32b)", 66.14, 84.88, 21.35),
]

# Qwen 50-cell benchmark medians from results/summary.csv
# (label, group_tag, raw_zstd1, bytesplit_zstd1, pipeline_zstd1, best_lossless)
DTYPE_ROWS = [
    ("fp32 (32b)", "Multi-byte float", 2.0865, 3.0107, 3.1917, 3.42565),
    ("fp16 (16b)", "Multi-byte float", 1.31365, 1.56335, 1.5752, 1.7525),
    ("bf16 (16b)", "Multi-byte float", 1.2915, 1.50545, 1.5960, 1.71335),
    ("int2 (packed)", "Sub-byte / 8-bit", 3.71865, 3.71865, 3.71865, 5.00005),
    ("fp8_e5m2 (8b)", "Sub-byte / 8-bit", 1.50495, 1.50495, 1.5307, 1.95195),
    ("int4 (packed)", "Sub-byte / 8-bit", 1.5470, 1.5470, 1.5470, 1.9168),
    ("fp8_e4m3 (8b)", "Sub-byte / 8-bit", 1.25675, 1.25675, 1.2682, 1.56055),
    ("int8 (8b)", "Sub-byte / 8-bit", 1.1000, 1.1000, 1.1021, 1.2666),
]

# Serial offload ROI parameters from results/cost_model/summary.csv
ROI_128 = dict(base_bytes=1234526, cand_bytes=1085457, base_ms=2.4161235, cand_ms=5.170105, thresh=0.05407258)
ROI_512 = dict(base_bytes=4890637, cand_bytes=4249030, base_ms=8.960315, cand_ms=15.350958, thresh=0.10006098)


def apply_editorial_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.0,
            "axes.titlesize": 9.5,
            "axes.titleweight": "regular",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.edgecolor": LIGHT_SLATE,
            "axes.linewidth": 0.8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": SLATE,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(-0.08, 1.07, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK, va="bottom", ha="left")


def check_text_overlaps(fig: plt.Figure, out_name: str) -> None:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fig_bbox = fig.get_window_extent(r)
    texts = [
        (t, t.get_window_extent(r))
        for t in fig.findobj(mpl.text.Text)
        if t.get_text().strip() and t.get_visible()
    ]
    overlaps = []
    for i, (t1, b1) in enumerate(texts):
        if b1.x0 < fig_bbox.x0 - 2 or b1.x1 > fig_bbox.x1 + 2 or b1.y0 < fig_bbox.y0 - 2 or b1.y1 > fig_bbox.y1 + 2:
            overlaps.append(f"CLIPPED: {t1.get_text()!r}")
        for t2, b2 in texts[i + 1 :]:
            if b1.overlaps(b2):
                overlaps.append(f"OVERLAP: {t1.get_text()!r} vs {t2.get_text()!r}")
    if overlaps:
        raise RuntimeError(f"[{out_name}] Layout defects:\n  " + "\n  ".join(overlaps))


def build_fig2_bugs(pdf_path: Path, png_path: Path) -> None:
    apply_editorial_style()
    fig = plt.figure(figsize=(10.6, 3.65), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.09, left=0.23, right=0.97, top=0.83, bottom=0.19)

    y_pos = np.arange(len(BUG_ROWS))[::-1]
    labels = [r[0] for r in BUG_ROWS]
    obs = np.array([r[1] for r in BUG_ROWS])
    fix = np.array([r[2] for r in BUG_ROWS])
    waste = np.array([r[3] for r in BUG_ROWS])

    # Panel a: Dumbbell hit-rate recovery
    ax1 = fig.add_subplot(gs[0, 0])
    panel_letter(ax1, "a")
    ax1.set_title("Prefix bugs erase up to 87 pp of cache hit rate", loc="left", pad=15)

    ax1.axvspan(-4.5, 4.5, color=TERRA_TINT, alpha=0.85, zorder=0)
    ax1.text(0.0, 5.55, "0% hit\ncollapse", fontsize=6.5, color=TERRA, ha="center", va="bottom")

    for i, y in enumerate(y_pos):
        if i % 2 == 0:
            ax1.axhspan(y - 0.42, y + 0.42, color=BG_SOFT, alpha=0.75, zorder=0)
        ax1.plot([obs[i], fix[i]], [y, y], color=LIGHT_SLATE, lw=2.8, solid_capstyle="round", zorder=2)
        mid = 0.5 * (obs[i] + fix[i]) if (fix[i] - obs[i]) > 12 else fix[i] + 5.0
        delta = fix[i] - obs[i]
        ax1.text(mid, y + 0.22, f"+{delta:.1f} pp", fontsize=6.7, color=TEAL, fontweight="bold", ha="center", va="bottom", zorder=5)

    ax1.scatter(obs, y_pos, s=56, facecolor="white", edgecolor=TERRA, linewidth=1.8, zorder=4, label="Observed buggy trace")
    ax1.scatter(fix, y_pos, s=58, facecolor=TEAL, edgecolor="white", linewidth=0.8, zorder=4, label="Canonicalized post-fix")

    ax1.set_xlim(-6.5, 102)
    ax1.set_ylim(-0.6, 5.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel("Cached input token hit rate")
    ax1.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.text(1.0, 1.01, "higher = better →", transform=ax1.transAxes, fontsize=6.8, color=SLATE, ha="right", va="bottom")
    ax1.legend(loc="lower left", frameon=False, ncol=2, bbox_to_anchor=(0.0, -0.27), handletextpad=0.3)

    # Panel b: Monthly USD waste lollipop (shared y!)
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax2.text(-0.08, 1.07, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", color=INK, va="bottom", ha="left")
    ax2.set_title("Monthly wasted spend (5k req/day)", loc="left", pad=15)

    for i, y in enumerate(y_pos):
        if i % 2 == 0:
            ax2.axhspan(y - 0.42, y + 0.42, color=BG_SOFT, alpha=0.75, zorder=0)
        ax2.plot([0, waste[i]], [y, y], color=TERRA, lw=2.4, solid_capstyle="round", alpha=0.75, zorder=2)
        ax2.text(waste[i] + 32, y, f"${waste[i]:,.0f}", fontsize=7.2, color=INK, fontweight=("bold" if waste[i] > 200 else "normal"), va="center", ha="left")

    ax2.scatter(waste, y_pos, s=56, color=TERRA, edgecolor="white", lw=0.8, zorder=4)
    ax2.set_xlim(0, 1340)
    ax2.set_xticks([0, 400, 800, 1200])
    ax2.set_xticklabels(["$0", "$400", "$800", "$1.2k"])
    ax2.set_xlabel("Estimated monthly waste (USD)")
    ax2.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", labelleft=False, length=0)

    check_text_overlaps(fig, pdf_path.name)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


def total_time_ms(bw_gb_s: np.ndarray, bytes_cnt: float, cpu_ms: float) -> np.ndarray:
    return cpu_ms + bytes_cnt / (bw_gb_s * 1.0e6)


def build_fig3_codec_roi(pdf_path: Path, png_path: Path) -> None:
    apply_editorial_style()
    fig = plt.figure(figsize=(10.6, 4.1), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.28, left=0.13, right=0.97, top=0.84, bottom=0.19)

    # Panel a: 8-dtype lossless compression progression
    ax1 = fig.add_subplot(gs[0, 0])
    panel_letter(ax1, "a")
    ax1.set_title("Byte-split lifts floats while 8-bit/packed dtypes track zstd", loc="left", pad=15)

    # Insert visual spacer between multi-byte floats (3) and sub-byte/8-bit (5)
    y_coords = np.array([8.3, 7.3, 6.3, 4.7, 3.7, 2.7, 1.7, 0.7])
    labels = [r[0] for r in DTYPE_ROWS]
    raw_z = np.array([r[2] for r in DTYPE_ROWS])
    bs_z = np.array([r[3] for r in DTYPE_ROWS])
    pipe_z = np.array([r[4] for r in DTYPE_ROWS])
    best_r = np.array([r[5] for r in DTYPE_ROWS])

    ax1.axvline(1.0, color=LIGHT_SLATE, lw=1.1, ls="--", zorder=1)
    ax1.text(1.04, 8.95, "1.0× raw", fontsize=6.7, color=SLATE, va="top", ha="left")
    ax1.axhline(5.5, color=GRID, lw=0.9, ls=":", zorder=1)
    ax1.text(5.32, 8.75, "Multi-byte floats", fontsize=6.7, color=COBALT, ha="right", va="bottom", fontweight="bold")
    ax1.text(5.32, 5.18, "8-bit & bit-packed", fontsize=6.7, color=TEAL, ha="right", va="bottom", fontweight="bold")

    for i, y in enumerate(y_coords):
        ax1.plot([1.0, best_r[i]], [y, y], color=LIGHT_SLATE, lw=1.8, zorder=2)

    # Draw byte-split as larger cobalt square, raw_z as slate ring, pipeline as teal diamond, best as ink star-circle
    ax1.scatter(bs_z, y_coords, marker="s", s=46, facecolor="none", edgecolor=COBALT, lw=1.4, zorder=4, label="Byte-split + zstd-1")
    ax1.scatter(raw_z, y_coords, marker="o", s=26, facecolor="white", edgecolor=SLATE, lw=1.3, zorder=5, label="Raw + zstd-1")
    ax1.scatter(pipe_z, y_coords, marker="D", s=34, facecolor=TEAL, edgecolor="white", lw=0.6, zorder=6, label="Pipeline zstd-1")
    ax1.scatter(best_r, y_coords, marker="o", s=38, facecolor=INK, edgecolor="white", lw=0.6, zorder=7, label="Best lossless (any level)")

    # Crisp callouts for headline takeaways
    ax1.text(best_r[0] + 0.14, y_coords[0], "3.43×", fontsize=7.0, color=INK, fontweight="bold", va="center")
    ax1.text(best_r[3] + 0.14, y_coords[3], "5.00×", fontsize=7.0, color=INK, fontweight="bold", va="center")

    ax1.set_xlim(0.75, 5.45)
    ax1.set_ylim(-0.05, 9.25)
    ax1.set_yticks(y_coords)
    ax1.set_yticklabels(labels)
    ax1.set_xticks([1, 2, 3, 4, 5])
    ax1.set_xticklabels(["1×", "2×", "3×", "4×", "5×"])
    ax1.set_xlabel("Median compression ratio (50 Qwen cache slices)")
    ax1.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.text(1.0, 1.01, "higher = smaller →", transform=ax1.transAxes, fontsize=6.8, color=SLATE, ha="right", va="bottom")
    ax1.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(-0.03, -0.17), handletextpad=0.3, columnspacing=0.9)

    # Panel b: Serial offload ROI curves (total time vs bandwidth)
    ax2 = fig.add_subplot(gs[0, 1])
    panel_letter(ax2, "b")
    ax2.set_title("Serial compression pays off only below 0.05–0.10 GB/s", loc="left", pad=15)

    bw = np.logspace(np.log10(0.015), np.log10(2.0), 300)
    t512_raw = total_time_ms(bw, ROI_512["base_bytes"], ROI_512["base_ms"])
    t512_pk = total_time_ms(bw, ROI_512["cand_bytes"], ROI_512["cand_ms"])
    t128_raw = total_time_ms(bw, ROI_128["base_bytes"], ROI_128["base_ms"])
    t128_pk = total_time_ms(bw, ROI_128["cand_bytes"], ROI_128["cand_ms"])

    ax2.axvspan(0.015, 0.10006, color=TEAL_TINT, alpha=0.85, zorder=0)
    ax2.axvspan(0.10006, 2.0, color=AMBER_TINT, alpha=0.65, zorder=0)
    ax2.text(0.035, 340, "Slow tier\nPack wins", fontsize=7.0, color=TEAL, fontweight="bold", ha="center", va="top")
    ax2.text(0.45, 340, "Fast link (NVMe / PCIe)\nRaw wins", fontsize=7.0, color=TERRA, fontweight="bold", ha="center", va="top")

    ax2.plot(bw, t512_raw, color=SLATE, lw=1.6, ls="--", zorder=3, label="Raw write (512 / 128 tok)")
    ax2.plot(bw, t512_pk, color=TEAL, lw=2.1, zorder=4, label="BytePack (512 tok)")
    ax2.plot(bw, t128_raw, color=SLATE, lw=1.6, ls="--", zorder=3)
    ax2.plot(bw, t128_pk, color=COBALT, lw=2.0, zorder=4, label="BytePack (128 tok)")

    # Exact crossover points
    y_x512 = total_time_ms(np.array([ROI_512["thresh"]]), ROI_512["base_bytes"], ROI_512["base_ms"])[0]
    y_x128 = total_time_ms(np.array([ROI_128["thresh"]]), ROI_128["base_bytes"], ROI_128["base_ms"])[0]
    ax2.scatter([ROI_512["thresh"]], [y_x512], s=42, facecolor=TEAL, edgecolor="white", lw=0.8, zorder=6)
    ax2.scatter([ROI_128["thresh"]], [y_x128], s=42, facecolor=COBALT, edgecolor="white", lw=0.8, zorder=6)

    ax2.annotate(
        "0.100 GB/s\n(512 tok)",
        xy=(ROI_512["thresh"], y_x512),
        xytext=(34, 16),
        textcoords="offset points",
        fontsize=6.8,
        color=TEAL,
        fontweight="bold",
        ha="left",
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8, shrinkB=4),
    )
    ax2.annotate(
        "0.054 GB/s\n(128 tok)",
        xy=(ROI_128["thresh"], y_x128),
        xytext=(-14, -28),
        textcoords="offset points",
        fontsize=6.8,
        color=COBALT,
        fontweight="bold",
        ha="right",
        arrowprops=dict(arrowstyle="-", color=COBALT, lw=0.8, shrinkB=4),
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.015, 2.0)
    ax2.set_ylim(2.0, 420.0)
    ax2.set_xticks([0.02, 0.05, 0.1, 0.5, 1.0])
    ax2.set_xticklabels(["0.02", "0.05", "0.1", "0.5", "1.0"])
    ax2.set_yticks([3, 10, 30, 100, 300])
    ax2.set_yticklabels(["3", "10", "30", "100", "300"])
    ax2.set_xlabel("Storage / network link bandwidth (GB/s)")
    ax2.set_ylabel("Total serial offload time (ms, log)")
    ax2.grid(True, which="major", color=GRID, lw=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(0.0, 1.01, "↓ faster offload", transform=ax2.transAxes, fontsize=6.8, color=SLATE, ha="left", va="bottom")
    ax2.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(-0.03, -0.17), handletextpad=0.35, columnspacing=0.9)

    check_text_overlaps(fig, pdf_path.name)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    build_fig2_bugs(
        repo / "paper" / "figures" / "fig2_prompt_cache_bugs.pdf",
        Path("/tmp/fig-preview/kvbytepack/fig2_prompt_cache_bugs.png"),
    )
    build_fig3_codec_roi(
        repo / "paper" / "figures" / "fig3_codec_and_roi.pdf",
        Path("/tmp/fig-preview/kvbytepack/fig3_codec_and_roi.png"),
    )
    print("Generated kvbytepack fig2 & fig3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
