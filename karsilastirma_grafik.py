#!/usr/bin/env python3
"""Ön deney karşılaştırma grafiği: hazır model ve ince ayarlı model, tüm kişiler ve küçük kişiler.

Kullanım:
  python karsilastirma_grafik.py sonuclar_hazir/sonuclar.csv sonuclar_ince/sonuclar.csv sonuclar/on_deney_karsilastirma.png
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Kategorik palet (sabit sıra, CVD için doğrulandı). İkisi zemine karşı düşük karşıtlıkta olduğundan
# her çizgi ayrıca işaret şekli ve doğrudan etiketle ayırt edilir.
YONTEMLER = [
    ("esit_aralikli", "Eşit aralıklı", "#2a78d6", "o"),
    ("ust_sinir_secim", "Üst sınır (gelecek bilinerek)", "#eb6834", "s"),
    ("uyarlanabilir", "Basit uyarlanabilir", "#1baf7a", "^"),
    ("rastgele", "Rastgele", "#eda100", "D"),
]
METIN, IKINCIL, IZGARA = "#1f1f1e", "#5f5e5a", "#e4e3df"


def oku(yol):
    return list(csv.DictReader(open(yol, encoding="utf-8")))


def ciz(ax, satirlar, grup, baslik):
    tavan = [float(r["kisi_tespit_orani"]) * 100 for r in satirlar
             if r["yontem"] == "tum_kareler" and r["grup"] == grup][0]
    ax.axhline(tavan, color=METIN, ls="--", lw=1, zorder=4)
    ax.annotate(f"Tüm kareler işlendiğinde %{tavan:.1f}".replace(".", ","), xy=(1, tavan),
                xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                ha="right", va="bottom", color=IKINCIL, fontsize=7.5)
    for kod, ad, renk, isaret in YONTEMLER:
        rr = sorted([r for r in satirlar if r["yontem"] == kod and r["grup"] == grup], key=lambda r: float(r["butce"]))
        if not rr:
            continue
        x = [float(r["butce"]) for r in rr]
        y = [float(r["kisi_tespit_orani"]) * 100 for r in rr]
        ax.plot(x, y, color=renk, lw=2, marker=isaret, ms=6, mec="white", mew=1, label=ad, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2])
    ax.set_xticklabels(["%1", "%2", "%5", "%10", "%20"])
    ax.minorticks_off()
    ax.set_title(baslik, fontsize=9.5, color=METIN, loc="left")
    ax.grid(axis="y", color=IZGARA, lw=0.8)
    ax.set_axisbelow(True)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color("#b9b8b2")
    ax.tick_params(colors=IKINCIL, labelsize=8)


def main():
    hazir, ince, cikti = sys.argv[1], sys.argv[2], sys.argv[3]
    veriler = [("Hazır model", oku(hazir)), ("İnce ayarlı model", oku(ince))]
    fig, axs = plt.subplots(2, 2, figsize=(8.6, 6.4), sharex=True)
    for i, (model, s) in enumerate(veriler):
        ciz(axs[i][0], s, "tum", f"{model} · tüm kişiler")
        ciz(axs[i][1], s, "kucuk", f"{model} · küçük kişiler (< 32 px)")
    # aynı sütunda iki model aynı ölçekte karşılaştırılsın; tavan etiketine yer kalsın
    for j in range(2):
        ust = max(axs[0][j].get_ylim()[1], axs[1][j].get_ylim()[1])
        for i in range(2):
            axs[i][j].set_ylim(0, ust * 1.12)
    for i in range(2):
        axs[i][0].set_ylabel("Kişi bazlı tespit oranı (%)", fontsize=8.5, color=IKINCIL)
    for j in range(2):
        axs[1][j].set_xlabel("İşlenen kare oranı (bütçe)", fontsize=8.5, color=IKINCIL)
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(cikti, dpi=200, facecolor="white")
    print("Grafik ->", cikti)


if __name__ == "__main__":
    main()
