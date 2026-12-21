# forensic-analyzer
Fotoğraf ve ses delillerinde sahtecilik tespit sistemi (ELA, EXIF, AI)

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
