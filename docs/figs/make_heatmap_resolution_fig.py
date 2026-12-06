"""Concept figure: how coarse SwinV2 Grad-CAM cells are compared with DR lesions at 512 px."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

S = 512
# IDRiD: 4288 px wide, fundus ~3500 px across ~12 mm -> ~290 px/mm; squashed to 512 wide -> ~35 px/mm
PX_PER_MM = 512 / 4288 * 290
sizes_um = {"Microaneurysm (~100 µm)": 100, "Small haemorrhage (~400 µm)": 400,
            "Optic disc (~1,800 µm)": 1800}
fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), dpi=200)
for ax, cells, title in [(axes[0], 16, "Stage 4 Grad-CAM: 16×16 cells, 32 px each"),
                         (axes[1], 32, "Stage 3 Grad-CAM: 32×32 cells, 16 px each")]:
    ax.add_patch(Rectangle((0, 0), S, S, color="black"))
    ax.add_patch(Circle((S / 2, S / 2), 0.47 * S, color="#b5502a"))
    step = S / cells
    for k in range(cells + 1):
        ax.plot([k * step] * 2, [0, S], color="white", lw=0.4, alpha=0.6)
        ax.plot([0, S], [k * step] * 2, color="white", lw=0.4, alpha=0.6)
    xy = [(150, 260), (215, 300), (360, 250)]
    cols = ["#22d3ee", "#facc15", "#f8fafc"]
    for (name, um), (x, y), c in zip(sizes_um.items(), xy, cols):
        r = max(um / 1000 * PX_PER_MM / 2, 1.2)
        ax.add_patch(Circle((x, y), r, color=c, zorder=3))
        ax.annotate(name, (x, y), (x - 60, y + 90 if c != "#f8fafc" else y - 80), color=c,
                    fontsize=9, arrowprops=dict(arrowstyle="-", color=c, lw=0.8), zorder=4)
    ax.add_patch(Rectangle((2 * step, 2 * step), step, step, fill=False, ec="#ef4444", lw=2, zorder=5))
    ax.text(3.3 * step, 2.6 * step, "one cell", color="#ef4444", fontsize=9, va="center")
    ax.set_xlim(0, S); ax.set_ylim(S, 0); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=12)
fig.suptitle("At 512 px input, one Grad-CAM cell is far larger than a microaneurysm\n"
             "(lesion sizes to horizontal scale for an IDRiD image squashed to 512×512)", fontsize=13, y=1.03)
fig.tight_layout()
fig.savefig("docs/figs/heatmap_resolution.png", bbox_inches="tight")
print(PX_PER_MM)
