# forensic-analyzer
Fotoğraf ve ses delillerinde sahtecilik tespit sistemi (ELA, EXIF, AI)

> Bu sistem bir ön eleme aracıdır; sonuçlar kesin kanıt değildir.

## Kurulum
Python 3.13 ile denenmiştir.
```bash
git clone https://github.com/omerberkayy/forensic-analyzer.git
cd forensic-analyzer
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma
```bash
streamlit run app.py
```
Image AI ve Audio AI modelleri ilk analizde Hugging Face'ten indirilir;
ilk kullanımda internet gerekir.

Desteklenen dosyalar (en fazla 25 MB): JPG, PNG, WAV, MP3, FLAC, M4A

## Modüller
| Modül | Ne yapar | Sınırı |
|---|---|---|
| ELA | Sıkıştırma farkından şüpheli bölge arar | Yalnızca JPEG; sahtelerin çoğunu kaçırabilir |
| EXIF | Tarih, cihaz, yazılım ve boyut tutarlılığına bakar | Üstveri silinebilir veya değiştirilebilir |
| Image AI | `dima806/deepfake_vs_real_image_detection` ile yapay üretim olasılığı | Yüzlere odaklı; bu projede ölçülmedi |
| Audio AI | `Heem2/Deepfake-audio-detection` ile 4 sn'lik parçaları inceler | Gerçek seslerde yanlış alarm verebilir |

## Genel risk skoru
Görüntü ağırlıkları: ELA %30, EXIF %25, Image AI %45. Ses: Audio AI %100.
Hatalı veya sonuçsuz modüller hesaba katılmaz.
0,35 altı düşük, 0,35-0,65 orta, 0,65 ve üstü yüksek risktir.
Bir modül 0,90 veya üstü verirse genel skor en az 0,50 olur.

## Ölçüm sonuçları
| Modül | Veri | Eşik | Kesinlik | Duyarlılık | AUC |
|---|---|---|---|---|---|
| ELA | 250 gerçek + 250 sahte (sentetik) | 0,35 | %74 | %22 | 0,68 |
| Audio AI | In-the-Wild, 194 kayıt | 0,50 | %75 | %85 | 0,85 |

## Test ve değerlendirme
```bash
pip install -r requirements-dev.txt
pytest
python -m evaluation.eval_audio --n 10
```

## Ortak kurallar

score: 0 = gerçek, 1 = sahte (tüm modüllerde aynı yön)
figures: değerler PIL.Image, matplotlib.figure.Figure veya numpy dizisi olabilir
Her analiz fonksiyonu hata fırlatmaz, AnalysisResult.error(...) döndürür
Fonksiyon imzası: analyze(file_bytes: bytes, filename: str) -> AnalysisResult

## ELA modülü (modules/ela.py)

Doku telafili, blok bazlı Error Level Analysis:
1. JPEG görüntü 75/85/95 kalitelerinde yeniden sıkıştırılır, fark (ELA) hesaplanır.
2. Görüntü 16x16 bloklara bölünür; her blok için ELA hatası ve doku (Laplacian) ölçülür.
3. Hata ~ doku ilişkisi robust doğrusal regresyonla uydurulur (kenar ve dokulu bölgeler doğal olarak yüksek ELA verir).
4. Beklenenden belirgin yüksek hatalı bloklar (robust z > 3.5, en az 4 komşu blok) şüpheli bölge olarak işaretlenir.
5. Skor en güçlü bölgenin sapmasından hesaplanır; karar `verdict_from_score` ile verilir.

Değerlendirme:
```bash
python scripts/make_synthetic_dataset.py --src kaynak_fotolar/ --out data/synthetic --n 250
python scripts/evaluate_ela.py --data data/synthetic --out results/
# CASIA v2 için: python scripts/evaluate_ela.py --data CASIA2/ --out results_casia/   (Au/ ve Tp/ klasörleri)
```
