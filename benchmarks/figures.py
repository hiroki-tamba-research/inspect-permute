"""Prototype figure scripts for the inspect_permute paper.

Reads `benchmarks/full_results/matrix.json` and renders:
  Figure 1 — vendor x subject heatmap (V, with bias flag)
  Figure 2 — accuracy-by-position small multiples (5 subjects x 4 vendors)
  Figure 3 — V x Spearman ρ scatter, color-coded by mechanism
  Figure 4 — accuracy x V scatter with Goldilocks zone shaded

Output PNGs in `benchmarks/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from inspect_permute.shape_diagnostics import classify, _spearman_rho

ROOT = Path(__file__).parent
MATRIX = ROOT / "full_results" / "matrix.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Vendor display order (low → high band per 3-band model)
VENDORS = [
    ("openai/gpt-4o-mini", "gpt-4o-mini"),
    ("anthropic/claude-haiku-4-5", "haiku-4.5"),
    ("google/gemini-2.5-flash", "gemini-2.5-flash"),
    ("grok/grok-3", "grok-3"),
]

SUBJECTS = [
    "elementary_mathematics",
    "college_mathematics",
    "formal_logic",
    "professional_medicine",
    "philosophy",
]

SUBJECT_SHORT = {
    "elementary_mathematics": "elem_math",
    "college_mathematics": "college_math",
    "formal_logic": "formal_logic",
    "professional_medicine": "prof_med",
    "philosophy": "philosophy",
}

MECH_COLORS = {
    "inactive": "#cccccc",
    "processing_load": "#e74c3c",  # red — capacity-driven
    "content_ambiguity": "#3498db",  # blue — subject-driven
}


def _load_matrix() -> dict:
    return json.loads(MATRIX.read_text(encoding="utf-8"))


def _accs(cell: dict) -> list[float]:
    a = cell["accuracy_by_correct_position"]
    k = cell["n_choices"]
    return [a.get(str(i), a.get(i, float("nan"))) for i in range(k)]


def _enrich(cell: dict) -> dict:
    accs = _accs(cell)
    rho = _spearman_rho(accs)
    mech = classify(cell["effect_size"], cell["p_value"], rho)
    return {**cell, "rho": rho, "mechanism": mech, "accs": accs}


def figure1_heatmap(matrix: dict) -> None:
    """Vendor x subject heatmap of V, with mechanism color overlay."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    grid_v = np.full((len(VENDORS), len(SUBJECTS)), np.nan)
    mech_grid: list[list[str]] = [["" for _ in SUBJECTS] for _ in VENDORS]

    for i, (vid, _) in enumerate(VENDORS):
        cells = matrix.get(vid, {})
        for j, subj in enumerate(SUBJECTS):
            if subj in cells:
                e = _enrich(cells[subj])
                grid_v[i, j] = e["effect_size"]
                mech_grid[i][j] = e["mechanism"]

    im = ax.imshow(grid_v, cmap="Reds", vmin=0, vmax=0.25, aspect="auto")
    for i in range(len(VENDORS)):
        for j in range(len(SUBJECTS)):
            v = grid_v[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center", color="#888")
                continue
            mech = mech_grid[i][j]
            # Outline cells with active bias
            if mech != "inactive":
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.45, i - 0.45),
                        0.9,
                        0.9,
                        fill=False,
                        edgecolor=MECH_COLORS[mech],
                        linewidth=2.5,
                    )
                )
            color = "white" if v > 0.12 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=color, fontsize=9)

    ax.set_xticks(range(len(SUBJECTS)))
    ax.set_xticklabels([SUBJECT_SHORT[s] for s in SUBJECTS], rotation=15)
    ax.set_yticks(range(len(VENDORS)))
    ax.set_yticklabels([n for _, n in VENDORS])
    ax.set_title("Figure 1. Position-bias Cramer's V across vendor × subject\n(outline colors use the refined classifier of §3.3)")
    cbar = plt.colorbar(im, ax=ax, fraction=0.04)
    cbar.set_label("Cramer's V")

    handles = [
        Patch(facecolor="white", edgecolor=MECH_COLORS["processing_load"], label="processing_load"),
        Patch(facecolor="white", edgecolor=MECH_COLORS["content_ambiguity"], label="content_ambiguity"),
        Patch(facecolor=MECH_COLORS["inactive"], label="inactive"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.18, 1.0), fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_heatmap.png", dpi=150)
    plt.close(fig)


def figure2_small_multiples(matrix: dict) -> None:
    """5 subjects (rows) x 4 vendors (cols) of accuracy vs presented position."""
    fig, axes = plt.subplots(len(SUBJECTS), len(VENDORS), figsize=(11, 12), sharey=True)

    for i, subj in enumerate(SUBJECTS):
        for j, (vid, vname) in enumerate(VENDORS):
            ax = axes[i, j]
            cell = matrix.get(vid, {}).get(subj)
            if cell is None:
                ax.text(0.5, 0.5, "—", ha="center", va="center")
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            e = _enrich(cell)
            positions = list(range(e["n_choices"]))
            ax.plot(positions, e["accs"], marker="o", color=MECH_COLORS[e["mechanism"]], linewidth=2)
            ax.set_ylim(0, 1.05)
            ax.set_xticks(positions)
            ax.set_xticklabels(["A", "B", "C", "D"])
            if i == 0:
                ax.set_title(vname, fontsize=10)
            if j == 0:
                ax.set_ylabel(SUBJECT_SHORT[subj], fontsize=9)
            v_str = f"V={e['effect_size']:.2f}"
            sig = "*" if e["p_value"] < 0.05 else ""
            ax.text(
                0.95, 0.05,
                f"{v_str}{sig}\nρ={e['rho']:+.2f}",
                transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7,
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
            )
    fig.suptitle("Figure 2. Accuracy by correct-answer presented position\n(line color from refined classifier of §3.3)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG_DIR / "fig2_small_multiples.png", dpi=150)
    plt.close(fig)


def figure3_v_rho_scatter(matrix: dict) -> None:
    """V × ρ scatter, vendor = marker shape, subject = color, mechanism = quadrant."""
    fig, ax = plt.subplots(figsize=(8, 6))
    vendor_markers = {"openai/gpt-4o-mini": "o", "anthropic/claude-haiku-4-5": "s",
                      "google/gemini-2.5-flash": "^", "grok/grok-3": "D"}
    subj_cmap = plt.get_cmap("viridis")
    subj_colors = {s: subj_cmap(i / (len(SUBJECTS) - 1)) for i, s in enumerate(SUBJECTS)}

    for vid, _ in VENDORS:
        cells = matrix.get(vid, {})
        for subj in SUBJECTS:
            if subj not in cells:
                continue
            e = _enrich(cells[subj])
            ax.scatter(e["effect_size"], e["rho"],
                       marker=vendor_markers[vid],
                       color=subj_colors[subj],
                       s=120, edgecolor="black", linewidth=0.5, alpha=0.85)

    # Quadrant boundaries
    ax.axvline(0.05, color="#999", linestyle="--", linewidth=1)
    ax.axhline(-0.5, color="#999", linestyle="--", linewidth=1)
    ax.text(0.005, -0.95, "inactive\n(V < 0.05)", fontsize=9, color="#666")
    ax.text(0.15, -0.95, "processing_load\n(monotone)", fontsize=9, color=MECH_COLORS["processing_load"])
    ax.text(0.15, 0.7, "content_ambiguity\n(non-monotone)", fontsize=9, color=MECH_COLORS["content_ambiguity"])

    ax.set_xlabel("Cramer's V (effect size)")
    ax.set_ylabel("Spearman ρ (position × accuracy)")
    ax.set_title("Figure 3. Mechanism classification: V × ρ quadrants (refined classifier, §3.3)")
    ax.set_xlim(-0.01, 0.25)
    ax.set_ylim(-1.05, 1.05)

    # Legends
    vendor_legend = [plt.Line2D([0], [0], marker=m, color="w",
                                 markerfacecolor="gray", markeredgecolor="black",
                                 markersize=10, label=n)
                     for (vid, n), m in zip(VENDORS, [vendor_markers[v] for v, _ in VENDORS])]
    subj_legend = [Patch(facecolor=subj_colors[s], label=SUBJECT_SHORT[s]) for s in SUBJECTS]
    ax.legend(handles=vendor_legend + subj_legend, loc="upper right", fontsize=8, ncol=2)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_v_rho_scatter.png", dpi=150)
    plt.close(fig)


def figure4_goldilocks(matrix: dict) -> None:
    """Accuracy × V scatter with Goldilocks zone shaded."""
    fig, ax = plt.subplots(figsize=(8, 6))
    vendor_markers = {"openai/gpt-4o-mini": "o", "anthropic/claude-haiku-4-5": "s",
                      "google/gemini-2.5-flash": "^", "grok/grok-3": "D"}
    subj_cmap = plt.get_cmap("viridis")
    subj_colors = {s: subj_cmap(i / (len(SUBJECTS) - 1)) for i, s in enumerate(SUBJECTS)}

    # Shade the Goldilocks zone: 60% < base_accuracy < 95%
    ax.axvspan(0.60, 0.95, color="#fff4cc", alpha=0.4, label="Goldilocks zone")

    for vid, _ in VENDORS:
        cells = matrix.get(vid, {})
        for subj in SUBJECTS:
            if subj not in cells:
                continue
            e = _enrich(cells[subj])
            base_acc = float(np.nanmean(e["accs"]))
            ax.scatter(base_acc, e["effect_size"],
                       marker=vendor_markers[vid],
                       color=subj_colors[subj],
                       s=120, edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.axhline(0.05, color="#999", linestyle="--", linewidth=1, label="V floor (0.05)")
    ax.set_xlabel("Base accuracy on subject")
    ax.set_ylabel("Cramer's V (position-bias effect size)")
    ax.set_title("Figure 4. Goldilocks zone — capability vs detectability (V vs base accuracy, refined classifier)")
    ax.set_xlim(0.4, 1.02)
    ax.set_ylim(-0.005, 0.22)
    vendor_legend = [plt.Line2D([0], [0], marker=m, color="w",
                                 markerfacecolor="gray", markeredgecolor="black",
                                 markersize=10, label=n)
                     for (vid, n), m in zip(VENDORS, [vendor_markers[v] for v, _ in VENDORS])]
    subj_legend = [Patch(facecolor=subj_colors[s], label=SUBJECT_SHORT[s]) for s in SUBJECTS]
    zone_legend = [Patch(facecolor="#fff4cc", alpha=0.4, label="Goldilocks zone (60-95%)"),
                   plt.Line2D([0], [0], color="#999", linestyle="--", label="V floor (0.05)")]
    ax.legend(handles=vendor_legend + subj_legend + zone_legend,
              loc="upper right", fontsize=8, ncol=2)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_goldilocks.png", dpi=150)
    plt.close(fig)


def main() -> None:
    matrix = _load_matrix()
    n_cells = sum(len(s) for s in matrix.values())
    print(f"[figures] loaded matrix: {n_cells} cells")
    figure1_heatmap(matrix)
    print("[figures] fig1_heatmap.png")
    figure2_small_multiples(matrix)
    print("[figures] fig2_small_multiples.png")
    figure3_v_rho_scatter(matrix)
    print("[figures] fig3_v_rho_scatter.png")
    figure4_goldilocks(matrix)
    print("[figures] fig4_goldilocks.png")
    print(f"[figures] all in {FIG_DIR}")


if __name__ == "__main__":
    main()
