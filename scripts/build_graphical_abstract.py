#!/usr/bin/env python3
"""Draw the submission graphical abstract from frozen V3 aggregate results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


WORK = Path(__file__).resolve().parents[1]
RESULTS = WORK / "results" / "CLEAN_PANEL_RESULTS.json"
OUTPUT = WORK / "generated"
OUTPUT.mkdir(exist_ok=True)


def card(ax, x, y, width, height, face, edge="#A7B8C2"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=1.1, edgecolor=edge, facecolor=face,
        )
    )


def main():
    data = json.loads(RESULTS.read_text())
    assert data["status"] == "completed_from_verified_frozen_checkpoints" and data["resamples"] == 2000
    clean = data["panels"]["Clean"]
    tau = clean["metrics"]["auroc"]["kendall_tau_b"]["median"]
    gap = clean["selection"]["auroc"]["gap_summary"]["auroc"]["mean"]
    assert data["test_examinations"] == 2216 and data["patient_clusters"] == 1843

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "pdf.fonttype": 42,
        "svg.fonttype": "none", "font.size": 11,
    })
    fig, ax = plt.subplots(figsize=(8.5, 3.05))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.5, 0.935, "Representation and aggregator choice in chest CT",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#1E394A")
    positions = [(0.025, 0.665, 0.27), (0.365, 0.665, 0.27), (0.705, 0.665, 0.27)]
    for (x, y, w), face in zip(positions, ("#EAF3F8", "#EEF5ED", "#F8F1E9")):
        card(ax, x, y, w, 0.205, face)
    for left, right in ((0.30, 0.36), (0.64, 0.70)):
        ax.annotate("", xy=(right, 0.767), xytext=(left, 0.767),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": "#496675"})

    ax.text(0.16, 0.82, "CT window input", ha="center", va="center", fontweight="bold", fontsize=11.5)
    for x, label, colour in ((0.055, "Lung", "#5795BA"),
                             (0.136, "Mediastinum", "#C88A72"),
                             (0.234, "Bone", "#8E94A2")):
        ax.add_patch(Rectangle((x, 0.735), 0.042, 0.041, facecolor=colour, edgecolor="white"))
        ax.text(x + 0.021, 0.705, label, ha="center", va="center", fontsize=8.5)
    ax.text(0.5, 0.815, "Frozen encoders", ha="center", va="center", fontweight="bold", fontsize=11.5)
    ax.text(0.5, 0.735, "ImageNet · SimCLR-Clean\nDINOv2 · RAD-DINO · DINOv3",
            ha="center", va="center", fontsize=9.4, linespacing=1.35)
    ax.text(0.84, 0.815, "Read-out comparison", ha="center", va="center", fontweight="bold", fontsize=11.5)
    ax.text(0.84, 0.724, "9 aggregators × 3 seeds\nselected by internal validation\nmacro AUROC",
            ha="center", va="center", fontsize=8.5, linespacing=1.15)

    card(ax, 0.025, 0.245, 0.45, 0.285, "#F4F7FA")
    card(ax, 0.525, 0.245, 0.45, 0.285, "#F4F7FA")
    ax.text(0.25, 0.465, "Aggregator rank agreement", ha="center", fontsize=11, fontweight="bold")
    ax.text(0.25, 0.37, rf"Median Kendall $\tau_b$ = {tau['point']:.2f}",
            ha="center", fontsize=13, fontweight="bold", color="#246A73")
    ax.text(0.25, 0.295, f"95% patient-bootstrap CI {tau['ci_low']:.2f}–{tau['ci_high']:.2f}",
            ha="center", fontsize=9.3)
    ax.text(0.75, 0.465, "Validation-selected transfer", ha="center", fontsize=11, fontweight="bold")
    ax.text(0.75, 0.37, f"Mean signed test AUROC gap = +{gap['point']:.5f}",
            ha="center", fontsize=11.4, fontweight="bold", color="#A35D32")
    ax.text(0.75, 0.295,
            f"Target-specific − transferred; 95% CI +{gap['ci_low']:.5f} to +{gap['ci_high']:.5f}",
            ha="center", fontsize=8.8)
    ax.text(0.5, 0.115,
            "Held-out internal test · 2,216 examinations / 1,843 patients · 18 labels",
            ha="center", fontsize=9.5, color="#435766")

    OUTPUT.mkdir(exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUTPUT / f"graphical_abstract.{extension}",
                    dpi=300, facecolor="white", bbox_inches=None)
    plt.close(fig)
    print(json.dumps({"tau": tau, "gap": gap, "size_px": [2550, 915]}))


if __name__ == "__main__":
    main()
