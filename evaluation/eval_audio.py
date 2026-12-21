# evaluation/eval_audio.py
# Paket 4 - Ses modelinin başarı ölçümü (In-the-Wild veri seti)
"""
Çalıştırma (proje kök klasöründen):
    python -m evaluation.eval_audio            # her sınıftan 100 ses (varsayılan)
    python -m evaluation.eval_audio --n 10     # hızlı deneme

Ne yapar:
1) VERİ: In-the-Wild veri setinden her sınıftan (gerçek / sahte) N ses indirir.
   Model seçiminde kullanılan test_sesler/kucuk_set/ dosyaları SHA-256 ile kontrol
   edilip dışarıda bırakılır (seçim ve ölçüm aynı seslerle yapılmasın diye).
   Sesler test_sesler/degerlendirme/ klasörüne kaydedilir; tekrar çalıştırınca
   yeniden indirilmez.
2) YÖNTEMLER: Üç aday model, uygulamadaki gibi "en yüksek parça skoru" ile.
   Seçilen model (Heem2) için ayrıca "parça ortalaması" ve "tüm kayıt tek parça".
3) ÖLÇÜTLER: accuracy, precision, recall, F1 (eşik 0,5), ROC-AUC, EER ve
   "şüpheli" bölgeye (0,35-0,65) düşen seslerin oranı.
4) ÇIKTILAR: evaluation/results/ klasörü
   ozet.csv, tahminler.csv, kullanilan_sesler.csv, karisiklik_*.png, roc.png
"""
import argparse
import csv
import glob
import hashlib
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

import modules.audio_model as am

VERI_SETI = "SpeechAntiSpoofingBenchmarks/InTheWild"
SECIM_KLASORU = "test_sesler/kucuk_set"          # model seçiminde kullanılan 20 ses
VERI_KLASORU = "test_sesler/degerlendirme"
SONUC_KLASORU = os.path.join("evaluation", "results")

ANA_MODEL = am.MODEL_ID                          # uygulamadaki model (Heem2)
MODELLER = [
    ANA_MODEL,
    "MelodyMachine/Deepfake-audio-detection",
    "Bisher/wav2vec2_ASV_deepfake_audio_detection",
]
ESIK = 0.5


def _sha256(veri: bytes) -> str:
    return hashlib.sha256(veri).hexdigest()


# ----------------------------------------------------------------------
# 1) Veri
# ----------------------------------------------------------------------
def veri_hazirla(n: int):
    """Her sınıftan n ses indirir (zaten varsa atlar). Döndürür: [(yol, sahte_mi), ...]"""
    os.makedirs(VERI_KLASORU, exist_ok=True)
    mevcut = {e: sorted(glob.glob(os.path.join(VERI_KLASORU, f"{e}_*"))) for e in ("bonafide", "spoof")}
    if all(len(v) >= n for v in mevcut.values()):
        print(f"Sesler zaten indirilmiş ({VERI_KLASORU}), tekrar indirilmiyor.")
    else:
        from datasets import Audio, load_dataset

        haric = {_sha256(open(y, "rb").read()) for y in glob.glob(os.path.join(SECIM_KLASORU, "*"))}
        print(f"Model seçiminde kullanılan {len(haric)} ses dışarıda bırakılacak.")

        ds = load_dataset(VERI_SETI, split="test", streaming=True)
        isimler = ds.features["label"].names              # ['bonafide', 'spoof']
        ds = ds.cast_column("audio", Audio(decode=False)).shuffle(seed=42, buffer_size=200)

        sayac = {e: len(mevcut[e]) for e in isimler}
        kaynaklar = []
        print("Sesler indiriliyor (birkaç dakika sürebilir)...")
        for i, satir in enumerate(ds, start=1):
            etiket = isimler[satir["label"]]
            veri = satir["audio"]["bytes"]
            if sayac[etiket] >= n or _sha256(veri) in haric:
                pass
            else:
                sayac[etiket] += 1
                uzanti = os.path.splitext(satir["path"] or "")[1] or ".wav"
                yol = os.path.join(VERI_KLASORU, f"{etiket}_{sayac[etiket]:03d}{uzanti}")
                with open(yol, "wb") as f:
                    f.write(veri)
                kaynaklar.append((os.path.basename(yol), satir["path"], etiket))
            if all(v >= n for v in sayac.values()):
                break
            if i % 100 == 0:
                print(f"  {i} kayıt tarandı... {sayac}")

        os.makedirs(SONUC_KLASORU, exist_ok=True)
        with open(os.path.join(SONUC_KLASORU, "kullanilan_sesler.csv"), "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(kaynaklar)

    dosyalar = []
    for e in ("bonafide", "spoof"):
        for yol in sorted(glob.glob(os.path.join(VERI_KLASORU, f"{e}_*")))[:n]:
            dosyalar.append((yol, e == "spoof"))
    print(f"Değerlendirme seti: {sum(not s for _, s in dosyalar)} gerçek, "
          f"{sum(s for _, s in dosyalar)} sahte\n")
    return dosyalar


# ----------------------------------------------------------------------
# 2) Tahminler
# ----------------------------------------------------------------------
def tahmin_et(model_id: str, dosyalar, tum_kayit: bool):
    """Uygulamadaki analiz hattını (yükleme, parçalara bölme, model) kullanır.
    Grafik üretmediği için analyze()'dan hızlıdır ama skor hesabı birebir aynıdır."""
    am.MODEL_ID = model_id
    am._load_model.cache_clear()                 # önbellekteki eski modeli bırak
    satirlar = []
    t0 = time.time()
    for k, (yol, sahte_mi) in enumerate(dosyalar, start=1):
        with open(yol, "rb") as f:
            audio = am._load_audio(f.read())
        parcalar, _ = am._split_segments(audio)
        if len(audio) < am.MIN_SEC * am.TARGET_SR or not parcalar:
            continue                             # çok kısa veya sessiz: analiz dışı
        p = [am._predict(seg) for _, _, seg in parcalar]
        satir = {"model": model_id, "dosya": os.path.basename(yol), "sahte_mi": int(sahte_mi),
                 "en_yuksek_parca": max(p), "parca_ortalamasi": float(np.mean(p)),
                 "parca_sayisi": len(p)}
        if tum_kayit:
            satir["tum_kayit"] = am._predict(audio)
        satirlar.append(satir)
        if k % 25 == 0:
            print(f"  {k}/{len(dosyalar)} ({time.time() - t0:.0f} sn)")
    am.MODEL_ID = ANA_MODEL
    am._load_model.cache_clear()
    return satirlar


# ----------------------------------------------------------------------
# 3) Ölçütler
# ----------------------------------------------------------------------
def olcutler(y, s):
    y, s = np.asarray(y), np.asarray(s)
    tahmin = (s >= ESIK).astype(int)
    cm = confusion_matrix(y, tahmin, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return {
        "n": len(y),
        "accuracy": accuracy_score(y, tahmin),
        "precision": precision_score(y, tahmin, zero_division=0),
        "recall": recall_score(y, tahmin, zero_division=0),
        "f1": f1_score(y, tahmin, zero_division=0),
        "roc_auc": roc_auc_score(y, s),
        "eer": (fpr[i] + fnr[i]) / 2,
        "supheli_orani": float(((s >= 0.35) & (s < 0.65)).mean()),
        "TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
    }, cm, (fpr, tpr)


def karisiklik_grafigi(cm, baslik, yol):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Gerçek", "Sahte"])
    ax.set_yticks([0, 1], ["Gerçek", "Sahte"])
    ax.set_xlabel("Model tahmini")
    ax.set_ylabel("Gerçek etiket")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(baslik, fontsize=9)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="sınıf başına ses sayısı")
    args = ap.parse_args()
    os.makedirs(SONUC_KLASORU, exist_ok=True)

    dosyalar = veri_hazirla(args.n)

    tum_satirlar, ozet, roc_verisi = [], [], []
    for model_id in MODELLER:
        print(f"=== {model_id} ===")
        satirlar = tahmin_et(model_id, dosyalar, tum_kayit=(model_id == ANA_MODEL))
        tum_satirlar += satirlar
        y = [r["sahte_mi"] for r in satirlar]

        yontemler = ["en_yuksek_parca"]
        if model_id == ANA_MODEL:
            yontemler += ["parca_ortalamasi", "tum_kayit"]
        for yontem in yontemler:
            o, cm, roc = olcutler(y, [r[yontem] for r in satirlar])
            ad = f"{model_id.split('/')[0]} ({yontem})"
            ozet.append({"model": model_id, "yontem": yontem, **o})
            roc_verisi.append((ad, roc, o["roc_auc"]))
            karisiklik_grafigi(cm, ad, os.path.join(
                SONUC_KLASORU, f"karisiklik_{model_id.split('/')[0]}_{yontem}.png"))
        print()

    # Kayıtlar
    with open(os.path.join(SONUC_KLASORU, "tahminler.csv"), "w", newline="", encoding="utf-8") as f:
        alanlar = ["model", "dosya", "sahte_mi", "en_yuksek_parca", "parca_ortalamasi",
                   "tum_kayit", "parca_sayisi"]
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(tum_satirlar)
    with open(os.path.join(SONUC_KLASORU, "ozet.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ozet[0].keys()))
        w.writeheader()
        w.writerows(ozet)

    # ROC eğrileri
    fig, ax = plt.subplots(figsize=(6, 5))
    for ad, (fpr, tpr), auc in roc_verisi:
        ax.plot(fpr, tpr, label=f"{ad}  AUC={auc:.2f}")
    ax.plot([0, 1], [0, 1], color="gray", ls=":", label="Rastgele tahmin")
    ax.set_xlabel("Yanlış alarm oranı (gerçeğe 'sahte' deme)")
    ax.set_ylabel("Yakalanan sahte oranı (recall)")
    ax.set_title("ROC eğrileri - In-the-Wild")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(SONUC_KLASORU, "roc.png"), dpi=150)
    plt.close(fig)

    # Özet tablo
    print("=== ÖZET (eşik 0,5) ===")
    print(f"{'Model':14s} {'Yöntem':17s} {'Acc':>5s} {'Prec':>5s} {'Rec':>5s} "
          f"{'F1':>5s} {'AUC':>5s} {'EER':>6s} {'Şüph.':>6s}  TP FN FP TN")
    for o in ozet:
        print(f"{o['model'].split('/')[0]:14s} {o['yontem']:17s} {o['accuracy']:5.2f} "
              f"{o['precision']:5.2f} {o['recall']:5.2f} {o['f1']:5.2f} {o['roc_auc']:5.2f} "
              f"%{o['eer'] * 100:5.1f} %{o['supheli_orani'] * 100:5.1f}  "
              f"{o['TP']:2d} {o['FN']:2d} {o['FP']:2d} {o['TN']:2d}")
    print(f"\nSonuçlar kaydedildi: {SONUC_KLASORU}")


if __name__ == "__main__":
    main()