"""Fig. 1 of the revised IEEE Access manuscript: (a) the stages of the revised generator (no power map),
(b) the coupling topology of the lattice (figures_springer/Fig2.tif, unchanged).
Run from the project root: .venv/Scripts/python.exe tools/figure1_v2.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

INK, INK2 = "#0b0b0b", "#52514e"
BLUE, BLUE_BG = "#2a78d6", "#e8f1fc"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]})
OUT = "ieee_access/latex/elahi1.png"
TMP = "figures_springer/fig1a_v2.png"

stages = [("512-bit key", "SHAKE-256\n12 words of 52 bits"),
          ("12D heterogeneous\nlattice", "2500 steps,\nportable arithmetic"),
          ("Ranking of 256\norbit samples", "S$_0$ = P,\nbijective"),
          ("Stage 3: chaos-\ndriven annealing", "Walsh spectrum\n+ DU cost"),
          ("Stage 4: constrained\nannealing, output basis", "coordinates raised,\nNL and DU kept")]
fig = plt.figure(figsize=(13.4, 3.1))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 13.4)
ax.set_ylim(-0.55, 2.55)
ax.axis("off")
w, h, y0, gap = 2.2, 2.1, 0.3, 0.45
cx = [0.2 + k * (w + gap) + w / 2 for k in range(len(stages))]
for k, (title, sub) in enumerate(stages):
    x0 = 0.2 + k * (w + gap)
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=BLUE_BG, ec=BLUE, lw=1.6))
    ax.text(x0 + w / 2, y0 + h * 0.70, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
    ax.text(x0 + w / 2, y0 + h * 0.25, sub, ha="center", va="center", fontsize=10.5, color=INK2)
    if k < len(stages) - 1:
        ax.add_patch(FancyArrowPatch((x0 + w + 0.04, y0 + h / 2), (x0 + w + gap - 0.04, y0 + h / 2),
                                     arrowstyle="-|>", mutation_scale=18, lw=2, color=INK2))
# the continued orbit drives both annealing stages: dashed line below the boxes
yl = -0.12
ax.plot([cx[1], cx[1], cx[4]], [y0 - 0.03, yl, yl], color=BLUE, lw=1.3, ls="--")
for k in (3, 4):
    ax.add_patch(FancyArrowPatch((cx[k], yl), (cx[k], y0 - 0.03), arrowstyle="-|>", mutation_scale=14,
                                 lw=1.3, color=BLUE))
ax.text((cx[1] + cx[3]) / 2, yl - 0.08, "continued orbit: swap positions and acceptance decisions",
        ha="center", va="top", fontsize=10, color=BLUE)
fig.savefig(TMP, dpi=600, facecolor="white")
plt.close(fig)

top = Image.open(TMP).convert("RGB")
topo = Image.open("figures_springer/Fig2.tif").convert("RGB")
W = 4110
top = top.resize((W, round(top.height * W / top.width)), Image.LANCZOS)
tw = round(W * 0.62)
topo = topo.resize((tw, round(topo.height * tw / topo.width)), Image.LANCZOS)
pad, lab = 60, 110
canvas = Image.new("RGB", (W, lab + top.height + pad + lab + topo.height + pad), "white")
canvas.paste(top, (0, lab))
y_b = lab + top.height + pad
canvas.paste(topo, ((W - tw) // 2, y_b + lab))
d = ImageDraw.Draw(canvas)
font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 100)
d.text((10, 0), "(a)", fill="black", font=font)
d.text((10, y_b), "(b)", fill="black", font=font)
small = canvas.resize((W // 2, canvas.height // 2), Image.LANCZOS)
small.save(OUT, dpi=(300, 300))
print("wrote", OUT, small.size)
