import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(9.2, 3.3), dpi=200)
ax.set_xlim(0, 100)
ax.set_ylim(0, 36)
ax.axis("off")

NAVY = "#1F3A5F"
LIGHT = "#EAF0F7"


def box(x, y, w, h, text, fc=LIGHT, ec=NAVY, bold=False, fs=7.6):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                       fc=fc, ec=ec, lw=1.1)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=NAVY if fc == LIGHT else "white",
            linespacing=1.25)


def arrow(x1, y1, x2, y2, style="-|>", rad=0.0, ls="-"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9,
                        lw=1.1, color=NAVY, connectionstyle=f"arc3,rad={rad}", linestyle=ls)
    ax.add_patch(a)


box(1, 14, 14, 9, "İHA video\nakışı\n(kare t)", bold=True)
box(19, 24, 25, 9, "Hafif risk işaretleri\nhareket · tespit güveni\nboyut · irtifa / açı", fs=7.2)
box(19, 4, 25, 9, "Geçmiş bilgi\nson işlenen kareden\nbu yana geçen süre", fs=7.2)
box(49, 14, 17, 9, "Risk skoru r(t)\n(kaçırılma\nolasılığı tahmini)", fc=NAVY, bold=True, fs=7.2)
box(71, 14, 15, 9, "Bütçe\ndenetleyicisi\n(işlenen oran ≤ B)", fs=7.2)
box(89, 14, 10.5, 9, "Tespit\nmodeli\n(seçilen\nkare)", fc=NAVY, bold=True, fs=7.2)

arrow(15.3, 19.5, 18.7, 28.5)
arrow(15.3, 17.5, 18.7, 8.5)
arrow(44.3, 28.5, 48.7, 20.5)
arrow(44.3, 8.5, 48.7, 16.5)
arrow(66.3, 18.5, 70.7, 18.5)
arrow(86.3, 18.5, 88.7, 18.5)
# geri besleme
arrow(94, 13.6, 31.5, 3.6, rad=-0.18, ls="--")
ax.text(64, 8.2, "tespit sonuçları risk işaretlerine geri beslenir", fontsize=6.6,
        color=NAVY, ha="center", style="italic")

import os
import sys

out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "assets", "yontem_sema.png"
)
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
fig.savefig(out_path, bbox_inches="tight", facecolor="white")
