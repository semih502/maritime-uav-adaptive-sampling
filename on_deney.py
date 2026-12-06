#!/usr/bin/env python3
"""
TÜBİTAK 2209-A ön deneyi: Eşit aralıklı kare örnekleme küçük kişileri kaçırıyor mu?

Adımlar (her biri ayrı komut):
  1) inceleme  : Etiket dosyasını inceler (videolar, kare sayısı, etiket yoğunluğu, kişi kimliği alanı).
  2) yolo_cevir: (İsteğe bağlı) Dedektörü ince ayar için etiketleri YOLO biçimine çevirir.
  3) tespit    : Seçilen videoların TÜM karelerinde dedektörü çalıştırıp sonuçları kaydeder.
  4) simulasyon: Kayıtlı tespitlerle farklı bütçelerde örneklemeyi simüle eder, tablo ve grafik üretir.

Örnek:
  python on_deney.py inceleme   --etiket instances_val_swimmer.json
  python on_deney.py tespit     --etiket instances_val_swimmer.json --resimler images/val --agirlik yolov8s.pt --videolar 0 1 2
  python on_deney.py simulasyon --etiket instances_val_swimmer.json --tespitler tespitler.jsonl --videolar 0 1 2
"""
import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
from collections import defaultdict

TRACK_ALANLARI = ["track_id", "instance_id", "object_id", "trackId", "track"]


# --------------------------------------------------------------------------- yardımcılar
def json_yukle(yol):
    with open(yol, encoding="utf-8") as f:
        return json.load(f)


def resim_yolu(klasor, dosya_adi):
    """Etikette .png yazıp resim .jpg ise (veya tersi) diğer uzantıyı da dener."""
    yol = os.path.join(klasor, dosya_adi)
    if os.path.exists(yol):
        return yol
    kok, uz = os.path.splitext(dosya_adi)
    for alt in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
        if alt != uz:
            aday = os.path.join(klasor, kok + alt)
            if os.path.exists(aday):
                return aday
    return None


def track_alani_bul(annotations):
    """Kişi kimliğini tutan alanı bulur (üst düzeyde veya 'attributes' içinde)."""
    if not annotations:
        return None
    a = annotations[0]
    for k in TRACK_ALANLARI:
        if k in a:
            return ("ust", k)
    attrs = a.get("attributes") or {}
    for k in TRACK_ALANLARI:
        if k in attrs:
            return ("attributes", k)
    return None


def track_degeri(ann, alan):
    yer, k = alan
    return ann[k] if yer == "ust" else ann["attributes"][k]


def video_kareleri(images, video_ids=None):
    """video_id -> frame_index'e göre sıralı image listesi."""
    v = defaultdict(list)
    for im in images:
        vid = im.get("video_id")
        if vid is None:
            continue
        if video_ids is not None and vid not in video_ids:
            continue
        v[vid].append(im)
    for vid in v:
        v[vid].sort(key=lambda im: im.get("frame_index", im["id"]))
    return dict(v)


def iou(a, b):
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def eslestir(gt_list, det_list, esik):
    """Açgözlü IoU eşleştirme. Tespit edilen GT kişi kimliklerini döndürür."""
    cift = []
    for gi, (tid, gb) in enumerate(gt_list):
        for di, db in enumerate(det_list):
            v = iou(gb, db)
            if v >= esik:
                cift.append((v, gi, di))
    cift.sort(reverse=True)
    kullanilan_g, kullanilan_d, bulunan = set(), set(), set()
    for v, gi, di in cift:
        if gi in kullanilan_g or di in kullanilan_d:
            continue
        kullanilan_g.add(gi)
        kullanilan_d.add(di)
        bulunan.add(gt_list[gi][0])
    return bulunan


# --------------------------------------------------------------------------- 1) inceleme
def komut_inceleme(a):
    d = json_yukle(a.etiket)
    images, anns = d.get("images", []), d.get("annotations", [])
    print(f"Toplam kare: {len(images)}  |  Toplam etiket: {len(anns)}")
    print("Kategoriler:", ", ".join(f"{c['id']}={c['name']}" for c in d.get("categories", [])))
    if anns:
        print("İlk etiketin alanları:", sorted(anns[0].keys()))
        if "attributes" in anns[0]:
            print("  attributes içindeki alanlar:", sorted((anns[0]["attributes"] or {}).keys()))
    alan = track_alani_bul(anns)
    if alan:
        print(f"Kişi kimliği alanı bulundu: {alan[1]} ({'üst düzey' if alan[0] == 'ust' else 'attributes içinde'})")
    else:
        print("UYARI: Kişi kimliği (track id) alanı bulunamadı. Yukarıdaki alan adlarını kontrol edip "
              "--track-alani ile belirtin. Kişi bazlı ölçüm için bu alan şarttır.")
    vids = video_kareleri(images)
    ann_say = defaultdict(int)
    for an in anns:
        ann_say[an["image_id"]] += 1
    print("\nVideo bazında etiket yoğunluğu:")
    print(f"{'video_id':>8} {'kare':>7} {'frame_index aralığı':>22} {'yoğunluk':>9} {'etiketsiz kare':>15}")
    for vid, ims in sorted(vids.items()):
        fi = [im.get("frame_index", 0) for im in ims]
        aralik = (max(fi) - min(fi) + 1) if fi else 0
        yog = len(ims) / aralik if aralik else 0
        bos = sum(1 for im in ims if ann_say[im["id"]] == 0)
        print(f"{vid:>8} {len(ims):>7} {f'{min(fi)}–{max(fi)}':>22} {yog:>8.0%} {bos:>15}")
    print("\nYoğunluk %100'e yakınsa her kare etiketli demektir (ön deney için uygun). "
          "Çok düşükse kareler seyrek etiketlenmiştir.")
    if images and "meta" in images[0]:
        m = images[0]["meta"]
        print("Üst veri örneği (ilk kare): irtifa =", m.get("altitude"), "| gimbal_pitch =", m.get("gimbal_pitch"),
              "| hız =", m.get("speed"))


# --------------------------------------------------------------------------- 2) yolo_cevir
def komut_yolo_cevir(a):
    d = json_yukle(a.etiket)
    kat = set(int(x) for x in a.kisi_kategorileri.split(","))
    vids = set(a.videolar) if a.videolar else None
    secili = [im for ims in video_kareleri(d["images"], vids).values() for im in ims][:: a.adim]
    sec_ids = {im["id"] for im in secili}
    by_img = defaultdict(list)
    for an in d["annotations"]:
        if an["image_id"] in sec_ids and an["category_id"] in kat:
            by_img[an["image_id"]].append(an["bbox"])
    os.makedirs(os.path.join(a.cikti, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.cikti, "labels"), exist_ok=True)
    eksik_resim = 0
    for im in secili:
        src = resim_yolu(a.resimler, im["file_name"])
        if src is None:
            eksik_resim += 1
            continue
        src = os.path.abspath(src)
        dst = os.path.join(a.cikti, "images", os.path.basename(src))
        if not os.path.exists(dst):
            try:
                os.symlink(src, dst)
            except OSError:  # Windows'ta sembolik bağ izni yoksa kopyala
                import shutil
                shutil.copy(src, dst)
        W, H = im["width"], im["height"]
        satirlar = []
        for x, y, w, h in by_img[im["id"]]:
            satirlar.append(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        base = os.path.splitext(im["file_name"])[0]
        with open(os.path.join(a.cikti, "labels", base + ".txt"), "w") as f:
            f.write("\n".join(satirlar))
    if eksik_resim:
        print(f"UYARI: {eksik_resim} karenin resmi '{a.resimler}' içinde bulunamadı ve atlandı.")
    print(f"{len(secili) - eksik_resim} kare YOLO biçimine çevrildi -> {a.cikti}")
    print("Bu klasörü eğitim için kullanın. Değerlendirmede kullanacağınız videoları buraya DAHİL ETMEYİN.")


# --------------------------------------------------------------------------- 3) tespit
def komut_tespit(a):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics kurulu değil:  pip install ultralytics")
    d = json_yukle(a.etiket)
    vids = video_kareleri(d["images"], set(a.videolar) if a.videolar else None)
    yapilan = set()
    if os.path.exists(a.cikti):
        with open(a.cikti, encoding="utf-8") as f:
            for satir in f:
                yapilan.add(json.loads(satir)["image_id"])
    isler = [im for ims in vids.values() for im in ims if im["id"] not in yapilan]
    yollar_tum = {im["id"]: resim_yolu(a.resimler, im["file_name"]) for im in isler}
    bulunamayan = [im for im in isler if yollar_tum[im["id"]] is None]
    if bulunamayan:
        ornek = bulunamayan[0]["file_name"]
        if len(bulunamayan) == len(isler):
            sys.exit(f"Hiçbir resim bulunamadı. Örnek: '{ornek}' dosyası '{a.resimler}' klasöründe yok. "
                     "--resimler klasörünü kontrol edin.")
        print(f"UYARI: {len(bulunamayan)} karenin resmi bulunamadı ve atlanacak (örnek: {ornek}).")
        isler = [im for im in isler if yollar_tum[im["id"]] is not None]
    print(f"İşlenecek kare: {len(isler)} (önceden yapılmış: {len(yapilan)})")
    model = YOLO(a.agirlik)
    siniflar = [int(x) for x in a.siniflar.split(",")] if a.siniflar else None
    with open(a.cikti, "a", encoding="utf-8") as out:
        for i in range(0, len(isler), a.toplu):
            parca = isler[i:i + a.toplu]
            yollar = [yollar_tum[im["id"]] for im in parca]
            sonuc = model.predict(yollar, imgsz=a.imgsz, conf=a.guven, classes=siniflar, verbose=False)
            for im, r in zip(parca, sonuc):
                kutular = []
                if r.boxes is not None and len(r.boxes):
                    for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                        kutular.append([x1, y1, x2 - x1, y2 - y1, s])
                out.write(json.dumps({"image_id": im["id"], "boxes": kutular}) + "\n")
            out.flush()
            print(f"\r{min(i + a.toplu, len(isler))}/{len(isler)}", end="", flush=True)
    print("\nBitti ->", a.cikti)


# --------------------------------------------------------------------------- 4) simülasyon
def kareler_ve_trackler(d, vids, kat, alan, det, iou_esik, guven):
    """Her video için: sıralı kare listesi, her karede görünen ve tespit edilen kişi kimlikleri."""
    by_img = defaultdict(list)
    for an in d["annotations"]:
        if an["category_id"] in kat:
            by_img[an["image_id"]].append(an)
    veriler = {}
    for vid, ims in vids.items():
        gorunen, bulunan, boyut = [], [], defaultdict(list)
        eksik = 0
        for im in ims:
            gt = [((vid, track_degeri(an, alan)), an["bbox"]) for an in by_img[im["id"]]]
            for tid, b in gt:
                boyut[tid].append(math.sqrt(max(b[2] * b[3], 0)))
            if im["id"] not in det:
                eksik += 1
            dl = [b for b in det.get(im["id"], []) if b[4] >= guven]
            gorunen.append({t for t, _ in gt})
            bulunan.append(eslestir(gt, dl, iou_esik))
        guvenler = [[b[4] for b in det.get(im["id"], [])] for im in ims]
        veriler[vid] = dict(kareler=ims, gorunen=gorunen, bulunan=bulunan, boyut=boyut, eksik=eksik,
                            guvenler=guvenler)
    return veriler


def degerlendir(veri, secili_idx, fps):
    """Seçilen karelere göre kişi bazlı tespit ve ilk tespit süresi."""
    ilk_gorunme, ilk_tespit = {}, {}
    sec = set(secili_idx)
    for i, (gor, bul) in enumerate(zip(veri["gorunen"], veri["bulunan"])):
        for t in gor:
            ilk_gorunme.setdefault(t, i)
        if i in sec:
            for t in bul:
                ilk_tespit.setdefault(t, i)
    gecikme = {t: (ilk_tespit[t] - ilk_gorunme[t]) / fps for t in ilk_tespit}
    return set(ilk_gorunme), set(ilk_tespit), gecikme


def oracle_secim(veri, k):
    """Açgözlü üst sınır: en çok yeni kişiyi tespit eden kareleri seçer (gelecek bilinerek)."""
    kalan = set().union(*veri["bulunan"]) if veri["bulunan"] else set()
    secili, adaylar = [], list(range(len(veri["bulunan"])))
    while len(secili) < k and kalan:
        en, en_i = 0, None
        for i in adaylar:
            n = len(veri["bulunan"][i] & kalan)
            if n > en:
                en, en_i = n, i
        if en_i is None:
            break
        secili.append(en_i)
        kalan -= veri["bulunan"][en_i]
        adaylar.remove(en_i)
    return secili


def uyarlanabilir_secim(guvenler, adim, baslangic, zayif_alt, zayif_ust, odak_say, odak_adim):
    """Basit çevrimiçi (nedensel) yöntem: güven tetikli odaklanma.

    - Normalde eşit aralıklı gibi her `adim` karede bir kare işler.
    - İşlenen normal bir karede zayıf bir tespit (zayif_alt <= güven < zayif_ust) varsa, sonraki
      `odak_say` kareyi `odak_adim` aralıkla işleyerek kişiyi doğrulamaya çalışır.
    - Odak kareleri krediden düşülür, sonraki normal kareler o kadar gecikir (ortalama hız sabit).
    - Toplam işlenen kare, aynı başlangıçtaki eşit aralıklı örneklemeyle birebir aynıdır.
    Yalnızca daha önce işlenmiş karelerin tespitlerini kullanır; geleceği görmez.
    """
    n = len(guvenler)
    butce = len(range(baslangic, n, adim))
    # kredi, kayan nokta hatası olmasın diye 1/adim biriminde tam sayı olarak tutulur (1 kare = adim birim)
    secili, kredi, odak_kalan, sonraki_odak = [], adim, 0, None
    for t in range(baslangic, n):
        if len(secili) >= butce:
            break
        odak_karesi = odak_kalan > 0 and t >= sonraki_odak
        if odak_karesi or kredi >= adim:
            kredi -= adim
            secili.append(t)
            if odak_karesi:
                odak_kalan -= 1
                sonraki_odak = t + odak_adim
            elif any(zayif_alt <= c < zayif_ust for c in guvenler[t]):
                odak_kalan, sonraki_odak = odak_say, t + odak_adim
        kredi += 1
    return secili


def komut_simulasyon(a):
    d = json_yukle(a.etiket)
    alan = ("ust", a.track_alani) if a.track_alani else track_alani_bul(d["annotations"])
    if not alan:
        sys.exit("Kişi kimliği alanı bulunamadı. Önce 'inceleme' çalıştırıp --track-alani verin.")
    kat = set(int(x) for x in a.kisi_kategorileri.split(","))
    det = {}
    with open(a.tespitler, encoding="utf-8") as f:
        for s in f:
            r = json.loads(s)
            det[r["image_id"]] = r["boxes"]
    vids = video_kareleri(d["images"], set(a.videolar) if a.videolar else None)
    vids = {v: ims for v, ims in vids.items() if any(im["id"] in det for im in ims)}
    if not vids:
        sys.exit("Tespit dosyasında bu videolara ait kare yok.")
    veriler = kareler_ve_trackler(d, vids, kat, alan, det, a.iou, a.guven)
    for v, x in veriler.items():
        if x["eksik"]:
            print(f"UYARI: video {v} içinde {x['eksik']} karenin tespiti yok; bu kareler 'tespit yok' sayıldı.")

    # kişi bilgileri
    tum_track, kucuk_track, sure = set(), set(), []
    for v, x in veriler.items():
        sayac = defaultdict(int)
        for g in x["gorunen"]:
            for t in g:
                sayac[t] += 1
        for t, n in sayac.items():
            tum_track.add(t)
            sure.append(n / a.fps)
            if statistics.median(x["boyut"][t]) < a.kucuk_esik:
                kucuk_track.add(t)

    butceler = [float(b) for b in a.butceler.split(",")]
    satirlar = []

    toplam_kare = sum(len(x["kareler"]) for x in veriler.values())

    def kaydet(yontem, butce, sonuc_listesi):
        # sonuc_listesi: [(gorunen, bulunan, gecikme, islenen_kare), ...] tekrarlar (video birleşik)
        for grup, kume in (("tum", tum_track), ("kucuk", kucuk_track)):
            if not kume:
                continue
            oranlar, gec = [], []
            for gor, bul, gk, _ in sonuc_listesi:
                oranlar.append(len(bul & kume) / len(kume))
                gec += [gk[t] for t in gk if t in kume]
            satirlar.append(dict(
                yontem=yontem, butce=butce, grup=grup, kisi_sayisi=len(kume),
                kisi_tespit_orani=statistics.mean(oranlar),
                kisi_tespit_std=statistics.pstdev(oranlar) if len(oranlar) > 1 else 0.0,
                ilk_tespit_sn_ort=statistics.mean(gec) if gec else float("nan"),
                ilk_tespit_sn_medyan=statistics.median(gec) if gec else float("nan"),
                islenen_kare_orani=statistics.mean(s[3] for s in sonuc_listesi) / toplam_kare))

    def birlesik(secimler):
        gor, bul, gk, say = set(), set(), {}, 0
        for v, idx in secimler.items():
            idx = list(idx)
            say += len(idx)
            g, b, k = degerlendir(veriler[v], idx, a.fps)
            gor |= g
            bul |= b
            gk.update(k)
        return gor, bul, gk, say

    # tüm kareler (üst sınır)
    kaydet("tum_kareler", 1.0, [birlesik({v: range(len(x["kareler"])) for v, x in veriler.items()})])
    for b in butceler:
        adim = max(1, round(1 / b))
        # eşit aralıklı: tüm başlangıç kaymaları ortalanır
        kaydet("esit_aralikli", b, [birlesik({v: range(o, len(x["kareler"]), adim) for v, x in veriler.items()})
                                    for o in range(adim)])
        # rastgele
        res = []
        for tohum in range(a.tohum):
            rnd = random.Random(tohum)
            res.append(birlesik({v: rnd.sample(range(len(x["kareler"])), max(1, round(b * len(x["kareler"]))))
                                 for v, x in veriler.items()}))
        kaydet("rastgele", b, res)
        # açgözlü üst sınır (gelecek bilinerek; gerçek bir yöntem değildir)
        kaydet("ust_sinir_secim", b, [birlesik({v: oracle_secim(x, max(1, round(b * len(x["kareler"]))))
                                                for v, x in veriler.items()})])
        # basit çevrimiçi yöntem (güven tetikli); eşit aralıklıyla aynı kaymalar ve aynı kare sayısı
        kaydet("uyarlanabilir", b, [birlesik({v: uyarlanabilir_secim(x["guvenler"], adim, o, a.zayif_alt, a.guven,
                                                                     a.odak_say, a.odak_adim)
                                              for v, x in veriler.items()}) for o in range(adim)])

    os.makedirs(a.cikti, exist_ok=True)
    tablo = os.path.join(a.cikti, "sonuclar.csv")
    with open(tablo, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)

    # özet
    print(f"\nVideolar: {sorted(veriler)} | kare: {toplam_kare} | kişi: {len(tum_track)} "
          f"(küçük, medyan kutu kenarı < {a.kucuk_esik:g}px: {len(kucuk_track)})")
    if sure:
        print(f"Kişilerin görünür kalma süresi (sn): medyan {statistics.median(sure):.1f}, "
              f"en kısa {min(sure):.1f}, en uzun {max(sure):.1f}")
    print(f"Uyarlanabilir yöntem: zayıf tespit {a.zayif_alt:g}–{a.guven:g}, odak {a.odak_say} kare, "
          f"{a.odak_adim} kare arayla")
    print(f"\n{'yöntem':<16}{'bütçe':>7}{'grup':>7}{'kişi tespit':>13}{'ilk tespit (sn, ort.)':>24}{'işlenen kare':>14}")
    for r in satirlar:
        print(f"{r['yontem']:<16}{r['butce']:>7.0%}{r['grup']:>7}{r['kisi_tespit_orani']:>12.1%}"
              f"{r['ilk_tespit_sn_ort']:>24.2f}{r['islenen_kare_orani']:>13.2%}")
    print("\nTablo ->", tablo)

    # grafik
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib yok, grafik atlandı (pip install matplotlib).")
        return
    renk = {"esit_aralikli": "#1F6FB2", "rastgele": "#8A8A8A", "uyarlanabilir": "#2E8B57",
            "ust_sinir_secim": "#C2571A"}
    ad = {"esit_aralikli": "Eşit aralıklı", "rastgele": "Rastgele", "uyarlanabilir": "Basit uyarlanabilir (güven tetikli)",
          "ust_sinir_secim": "Üst sınır (açgözlü, gelecek bilinerek)"}
    gruplar = [g for g in ("tum", "kucuk") if any(r["grup"] == g for r in satirlar)]
    fig, axs = plt.subplots(1, len(gruplar) + 1, figsize=(5 * (len(gruplar) + 1), 4))
    for ax, g in zip(axs, gruplar):
        ust = [r for r in satirlar if r["yontem"] == "tum_kareler" and r["grup"] == g][0]["kisi_tespit_orani"]
        ax.axhline(ust * 100, color="black", ls="--", lw=1, label="Tüm kareler")
        for y in renk:
            rr = sorted([r for r in satirlar if r["yontem"] == y and r["grup"] == g], key=lambda r: r["butce"])
            ax.errorbar([r["butce"] * 100 for r in rr], [r["kisi_tespit_orani"] * 100 for r in rr],
                        yerr=[r["kisi_tespit_std"] * 100 for r in rr], marker="o", color=renk[y], label=ad[y], capsize=3)
        ax.set_xscale("log")
        ax.set_xticks([b * 100 for b in butceler])
        ax.set_xticklabels([f"%{b * 100:g}" for b in butceler])
        ax.set_xlabel("İşlenen kare oranı (bütçe)")
        ax.set_ylabel("Kişi bazlı tespit oranı (%)")
        ax.set_title("Tüm kişiler" if g == "tum" else f"Küçük kişiler (< {a.kucuk_esik:g}px)")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    axs[-1].hist(sure, bins=20, color="#1F6FB2")
    axs[-1].set_xlabel("Görünür kalma süresi (sn)")
    axs[-1].set_ylabel("Kişi sayısı")
    axs[-1].set_title("Kişilerin görünür kalma süresi")
    fig.tight_layout()
    g = os.path.join(a.cikti, "on_deney_grafik.png")
    fig.savefig(g, dpi=160)
    print("Grafik ->", g)


# --------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="komut", required=True)

    i = s.add_parser("inceleme")
    i.add_argument("--etiket", required=True, help="COCO biçimli etiket JSON dosyası")

    y = s.add_parser("yolo_cevir")
    y.add_argument("--etiket", required=True)
    y.add_argument("--resimler", required=True)
    y.add_argument("--cikti", default="yolo_egitim")
    y.add_argument("--videolar", type=int, nargs="*", help="Eğitimde kullanılacak video_id'ler")
    y.add_argument("--adim", type=int, default=10, help="Her kaç karede bir alınsın (varsayılan 10)")
    y.add_argument("--kisi-kategorileri", default="1,2")

    t = s.add_parser("tespit")
    t.add_argument("--etiket", required=True)
    t.add_argument("--resimler", required=True, help="Karelerin bulunduğu klasör")
    t.add_argument("--agirlik", default="yolov8s.pt", help="YOLO ağırlık dosyası")
    t.add_argument("--videolar", type=int, nargs="*", help="Değerlendirilecek video_id'ler (boşsa hepsi)")
    t.add_argument("--siniflar", default="0", help="Tutulacak dedektör sınıfları (COCO'da kişi=0). Boş: hepsi")
    t.add_argument("--imgsz", type=int, default=1280)
    t.add_argument("--guven", type=float, default=0.05, help="Kaydedilecek en düşük güven (düşük tutun)")
    t.add_argument("--toplu", type=int, default=8)
    t.add_argument("--cikti", default="tespitler.jsonl")

    m = s.add_parser("simulasyon")
    m.add_argument("--etiket", required=True)
    m.add_argument("--tespitler", default="tespitler.jsonl")
    m.add_argument("--videolar", type=int, nargs="*")
    m.add_argument("--kisi-kategorileri", default="1,2")
    m.add_argument("--track-alani", default=None, help="Kişi kimliği alanı (otomatik bulunamazsa)")
    m.add_argument("--butceler", default="0.01,0.02,0.05,0.1,0.2")
    m.add_argument("--iou", type=float, default=0.3, help="Eşleşme IoU eşiği (küçük nesnelerde 0.3 önerilir)")
    m.add_argument("--guven", type=float, default=0.25, help="Tespit güven eşiği")
    m.add_argument("--fps", type=float, default=30.0)
    m.add_argument("--kucuk-esik", type=float, default=32.0, help="Küçük kişi: medyan kutu kenarı (px) bu değerden küçük")
    m.add_argument("--tohum", type=int, default=10, help="Rastgele örnekleme tekrar sayısı")
    m.add_argument("--zayif-alt", type=float, default=0.05,
                   help="Uyarlanabilir yöntem: bu güvenin üstü ve --guven altı 'zayıf tespit' sayılır")
    m.add_argument("--odak-say", type=int, default=2, help="Uyarlanabilir yöntem: zayıf tespitten sonra işlenecek ek kare")
    m.add_argument("--odak-adim", type=int, default=5, help="Uyarlanabilir yöntem: ek kareler arası aralık (kare)")
    m.add_argument("--cikti", default="sonuclar")

    a = p.parse_args()
    {"inceleme": komut_inceleme, "yolo_cevir": komut_yolo_cevir,
     "tespit": komut_tespit, "simulasyon": komut_simulasyon}[a.komut](a)


if __name__ == "__main__":
    main()