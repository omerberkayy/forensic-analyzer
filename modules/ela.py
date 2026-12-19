"""
Error Level Analysis (ELA) modülü.

Yöntem (özet):
  1. JPEG görüntü bilinen kalitelerde (75, 85, 95) yeniden sıkıştırılır,
     orijinal ile fark (hata seviyesi) hesaplanır.
  2. Görüntü 16x16 bloklara bölünür; her blok için ortalama ELA hatası ve
     doku miktarı (Laplacian enerjisi) çıkarılır.
  3. Doku telafisi: ELA kenar/dokulu bölgelerde doğal olarak yüksektir.
     Hata ~ doku ilişkisi tüm bloklara sağlam (robust) doğrusal regresyonla
     uydurulur; her bloğun bu çizgiden sapması (artık) hesaplanır.
  4. Artıklar medyan/MAD ile z-skora çevrilir. z > Z_THRESHOLD olan ve en az
     MIN_COMPONENT_BLOCKS komşu bloktan oluşan bölgeler "şüpheli" sayılır.
  5. En güçlü şüpheli bölgenin sapma büyüklüğünden 0-1 arası skor üretilir;
     üç kaliteden en yüksek skoru veren sonuç raporlanır.

score: 0 = gerçek, 1 = sahte (core/common.py ile aynı yön)
"""

from io import BytesIO
from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from matplotlib import colormaps
from matplotlib.figure import Figure
from scipy import ndimage

from core.common import AnalysisResult, Verdict, verdict_from_score

# ---- Parametreler (değerlendirme scripti ile ayarlandı) ----
RESAVE_QUALITIES = (75, 85, 95)  # denenen yeniden sıkıştırma kaliteleri;
                                 # en güçlü sapmayı veren seçilir
RESAVE_QUALITY = 90          # yalnızca kalite tahmini uyarısı için referans
BLOCK = 16                   # blok boyutu (JPEG 8x8 ızgarasının katı)
Z_THRESHOLD = 3.5            # şüpheli blok eşiği (robust z-skoru)
MIN_COMPONENT_BLOCKS = 4     # bundan küçük şüpheli kümeler gürültü sayılır
MAX_ANALYSIS_SIDE = 2048     # çok büyük fotoğraflar bu boyuta küçültülür
STRENGTH_SCALE = 8.0         # skor eğrisinin ölçeği (bkz. _score_from_components)

ZERO_EVIDENCE_NOTE = (
    "ELA tek başına kesin kanıt değildir; sonuç diğer yöntemlerle "
    "(EXIF, AI modeli) birlikte değerlendirilmelidir."
)


# --------------------------------------------------------------------------
# JPEG kalite tahmini
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _reference_tables():
    """PIL ile 1..100 kalitede kaydedilen standart (IJG) luminans tabloları."""
    tiny = Image.new("RGB", (8, 8))
    tables = {}
    for q in range(1, 101):
        buf = BytesIO()
        tiny.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        tables[q] = np.array(Image.open(buf).quantization[0], dtype=float)
    return tables


def estimate_jpeg_quality(img: Image.Image):
    """Kuantalama tablosundan yaklaşık JPEG kalitesini tahmin eder.

    Döndürür: (kalite, standart_tablo_mu). Kamera üreticileri kendi
    tablolarını kullanabildiğinden sonuç yaklaşık bir değerdir.
    """
    qt = getattr(img, "quantization", None)
    if not qt or 0 not in qt:
        return None, False
    lum = np.array(qt[0], dtype=float)
    best_q, best_err = None, float("inf")
    for q, ref in _reference_tables().items():
        err = float(np.mean(np.abs(ref - lum)))
        if err < best_err:
            best_q, best_err = q, err
    return best_q, best_err < 0.5


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------
def _ela_difference(img: Image.Image, quality: int) -> np.ndarray:
    """Yeniden sıkıştırma farkı, HxW float32 (kanal ortalaması, 0-255).

    Gri tonlu JPEG'ler gri olarak yeniden sıkıştırılır; RGB'ye çevirip
    kaydetmek sahte renk (chroma) hatası üretir.
    """
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert(img.mode)
    diff = np.asarray(ImageChops.difference(img, resaved), dtype=np.float32)
    return diff.mean(axis=2) if diff.ndim == 3 else diff


def _block_mean(arr: np.ndarray, block: int) -> np.ndarray:
    h, w = arr.shape
    hb, wb = h // block, w // block
    a = arr[: hb * block, : wb * block]
    return a.reshape(hb, block, wb, block).mean(axis=(1, 3))


def _texture_map(rgb: Image.Image) -> np.ndarray:
    """Piksel başına doku enerjisi: luminansın mutlak Laplacian'ı."""
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    return np.abs(ndimage.laplace(gray))


def _robust_fit(x: np.ndarray, y: np.ndarray, iters: int = 3):
    """Aykırı değerlere dayanıklı doğrusal uydurma (y ≈ a*x + b).

    Her turda, artığı medyandan 2.5 MAD'den fazla sapan noktalar
    dışlanarak yeniden uydurulur.
    """
    mask = np.ones_like(x, dtype=bool)
    a, b = 0.0, float(np.median(y))
    for _ in range(iters):
        if mask.sum() < 10 or np.ptp(x[mask]) < 1e-6:
            break
        a, b = np.polyfit(x[mask], y[mask], 1)
        r = y - (a * x + b)
        med = np.median(r[mask])
        mad = np.median(np.abs(r[mask] - med)) + 1e-6
        mask = np.abs(r - med) < 2.5 * 1.4826 * mad
    return float(a), float(b)


def _score_from_components(components) -> float:
    """En güçlü şüpheli bölgenin sapmasını 0-1 skora dönüştürür.

    Eşiğin (Z_THRESHOLD) ne kadar üstünde olduğu doygun üstel eğriyle
    ölçeklenir. STRENGTH_SCALE, sentetik geliştirme setinde gerçek
    görüntülerin ~%90'ı 0.35'in altında kalacak şekilde seçildi.
    """
    if not components:
        return 0.0
    zmax = max(c["mean_z"] for c in components)
    return float(1.0 - np.exp(-max(0.0, zmax - Z_THRESHOLD) / STRENGTH_SCALE))


# --------------------------------------------------------------------------
# Ana analiz
# --------------------------------------------------------------------------
def compute_features(original: Image.Image, qualities=RESAVE_QUALITIES):
    """Her kalitede analiz yapar, en yüksek skoru vereni döndürür.

    Sahte bölgenin hangi kalitede belirginleşeceği, görüntünün sıkıştırma
    geçmişine bağlıdır; bu yüzden birden fazla kalite denenir.
    """
    if isinstance(qualities, int):
        qualities = (qualities,)
    best = None
    for q in qualities:
        f = _features_at_quality(original, q)
        f["quality"] = q
        if best is None or f["score"] > best["score"]:
            best = f
    return best


def _features_at_quality(original: Image.Image, quality: int):
    """Tek kalitede, görselleştirme olmadan sayısal analiz."""
    work = original.convert("L" if original.mode == "L" else "RGB")
    scale = 1.0
    if max(work.size) > MAX_ANALYSIS_SIDE:
        # Not: küçültme JPEG izlerini bozar; yalnızca çok büyük dosyalarda.
        scale = MAX_ANALYSIS_SIDE / max(work.size)
        work = work.resize((int(work.width * scale), int(work.height * scale)),
                           Image.LANCZOS)
    rgb = work.convert("RGB")

    diff = _ela_difference(work, quality)
    texture = _texture_map(rgb)

    err_b = _block_mean(diff, BLOCK)
    tex_b = _block_mean(texture, BLOCK)

    # Neredeyse düz / doymuş (beyaz-siyah) bloklar ELA'da her zaman ~0 verir;
    # bunları regresyona katmıyoruz.
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    lum_b = _block_mean(gray, BLOCK)
    valid = (lum_b > 8) & (lum_b < 247)
    if valid.sum() < 20:
        valid = np.ones_like(valid)

    x = np.log1p(tex_b)
    y = np.log1p(err_b)
    a, b = _robust_fit(x[valid], y[valid])
    resid = y - (a * x + b)

    med = np.median(resid[valid])
    mad = np.median(np.abs(resid[valid] - med)) * 1.4826 + 1e-6
    z = (resid - med) / mad
    z[~valid] = 0.0

    # Şüpheli blokları komşuluk kümelerine ayır, küçükleri ele
    cand = z > Z_THRESHOLD
    labels, n = ndimage.label(cand, structure=np.ones((3, 3)))
    components = []
    keep = np.zeros_like(cand)
    for i in range(1, n + 1):
        comp = labels == i
        size = int(comp.sum())
        if size >= MIN_COMPONENT_BLOCKS:
            keep |= comp
            ys, xs = np.where(comp)
            components.append({
                "blocks": size,
                "mean_z": float(z[comp].mean()),
                "bbox": [int(xs.min() * BLOCK), int(ys.min() * BLOCK),
                         int((xs.max() + 1) * BLOCK), int((ys.max() + 1) * BLOCK)],
            })
    components.sort(key=lambda c: c["blocks"], reverse=True)

    n_valid = int(valid.sum())
    suspicious_ratio = float(keep.sum()) / max(n_valid, 1)
    mean_z = float(z[keep].mean()) if keep.any() else 0.0
    score = _score_from_components(components)

    return {
        "rgb": rgb, "diff": diff, "z": z, "keep": keep, "valid": valid,
        "err_b": err_b, "tex_b": tex_b, "fit": (a, b),
        "components": components, "scale": scale,
        "suspicious_ratio": suspicious_ratio, "mean_z": mean_z,
        "mean_error": float(diff.mean()), "score": score,
    }


def _figures(f: dict) -> dict:
    rgb, diff, z = f["rgb"], f["diff"], f["z"]

    # 1) Klasik ELA görüntüsü (otomatik parlaklık)
    p99 = float(np.percentile(diff, 99.5)) or 1.0
    ela_vis = np.clip(diff * (255.0 / p99), 0, 255).astype(np.uint8)
    ela_img = Image.fromarray(ela_vis).convert("RGB")

    # 2) Doku telafili şüphe haritası, fotoğraf üzerine bindirilmiş
    zn = np.clip(z / (2 * Z_THRESHOLD), 0, 1)
    zmap = Image.fromarray((zn * 255).astype(np.uint8)).resize(
        (z.shape[1] * BLOCK, z.shape[0] * BLOCK), Image.NEAREST)
    canvas = Image.new("L", rgb.size, 0)
    canvas.paste(zmap, (0, 0))
    canvas = canvas.filter(ImageFilter.GaussianBlur(BLOCK / 2))
    colored = colormaps["jet"](np.asarray(canvas) / 255.0)[:, :, :3]
    heat = Image.fromarray((colored * 255).astype(np.uint8))
    overlay = Image.blend(rgb, heat, 0.45)

    # 3) Şüpheli bölgeler kutu ile
    boxed = rgb.copy()
    draw = ImageDraw.Draw(boxed)
    width = max(2, rgb.width // 250)
    for i, c in enumerate(f["components"][:5]):
        draw.rectangle(c["bbox"], outline=(255, 0, 0), width=width)
        draw.text((c["bbox"][0] + 4, c["bbox"][1] + 2), f"#{i + 1}",
                  fill=(255, 0, 0))

    # 4) Doku - hata grafiği (yöntemi açıklamak için)
    fig = Figure(figsize=(5, 3.6), dpi=110)
    ax = fig.add_subplot(111)
    x = np.log1p(f["tex_b"]).ravel()
    y = np.log1p(f["err_b"]).ravel()
    keep = f["keep"].ravel()
    ax.scatter(x[~keep], y[~keep], s=4, alpha=0.35, color="#4a7bd1",
               label="Normal bloklar")
    if keep.any():
        ax.scatter(x[keep], y[keep], s=10, color="#d62728",
                   label="Şüpheli bloklar")
    a, b = f["fit"]
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, a * xs + b, color="black", lw=1.2, label="Beklenen hata")
    ax.set_xlabel("log(1 + doku enerjisi)")
    ax.set_ylabel("log(1 + ELA hatası)")
    ax.set_title("Blok bazında doku - hata ilişkisi", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()

    return {
        f"ELA (kalite {f['quality']})": ela_img,
        "Doku telafili şüphe haritası": overlay,
        "Şüpheli bölgeler": boxed,
        "Doku - hata grafiği": fig,
    }


def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    try:
        original = Image.open(BytesIO(file_bytes))

        if original.format != "JPEG":
            return AnalysisResult(
                method="ELA",
                score=0.0,
                verdict=Verdict.INCONCLUSIVE,
                findings=[
                    f"Dosya formatı {original.format}. ELA, JPEG sıkıştırma "
                    "izlerine dayandığı için yalnızca JPEG görüntülerde "
                    "anlamlı sonuç verir.",
                ],
                details={"format": original.format},
            )

        est_q, standard_table = estimate_jpeg_quality(original)
        f = compute_features(original)
        score = f["score"]
        verdict = verdict_from_score(score)

        findings = []
        if est_q is not None:
            src = "standart tablo" if standard_table else "üreticiye özel tablo, yaklaşık"
            findings.append(f"Tahmini JPEG kalitesi: {est_q} ({src}).")
            if est_q < RESAVE_QUALITY - 15:
                findings.append(
                    "Görüntü düşük kalitede sıkıştırılmış; yoğun sıkıştırma "
                    "ELA izlerini zayıflatır, sonuç daha az güvenilirdir.")
            elif est_q >= 98:
                findings.append(
                    "Görüntü çok yüksek kalitede kaydedilmiş; tüm görüntüde "
                    "yüksek hata görülmesi normaldir.")

        comps = f["components"]
        if comps:
            findings.append(
                f"{len(comps)} şüpheli bölge bulundu; görüntünün "
                f"%{f['suspicious_ratio'] * 100:.1f}'i çevresinden belirgin "
                f"farklı sıkıştırma hatası gösteriyor "
                f"(ortalama sapma {f['mean_z']:.1f} σ).")
            for i, c in enumerate(comps[:3]):
                x0, y0, x1, y1 = c["bbox"]
                findings.append(
                    f"Bölge #{i + 1}: ({x0},{y0})-({x1},{y1}) piksel, "
                    f"{c['blocks']} blok, sapma {c['mean_z']:.1f} σ.")
            findings.append(
                "Bu bölgeler farklı bir kaynaktan eklenmiş veya sonradan "
                "düzenlenmiş olabilir.")
        else:
            findings.append(
                "Görüntü genelinde sıkıştırma hatası dokuyla tutarlı; "
                "belirgin şekilde ayrışan bir bölge bulunamadı.")
        if f["scale"] < 1:
            findings.append(
                f"Görüntü analiz için %{f['scale'] * 100:.0f} oranında "
                "küçültüldü.")
        findings.append(ZERO_EVIDENCE_NOTE)

        return AnalysisResult(
            method="ELA",
            score=score,
            verdict=verdict,
            findings=findings,
            figures=_figures(f),
            details={
                "resave_qualities_tried": list(RESAVE_QUALITIES),
                "selected_quality": f["quality"],
                "estimated_jpeg_quality": est_q,
                "standard_quant_table": standard_table,
                "block_size": BLOCK,
                "z_threshold": Z_THRESHOLD,
                "mean_error": round(f["mean_error"], 3),
                "suspicious_ratio": round(f["suspicious_ratio"], 4),
                "mean_z_suspicious": round(f["mean_z"], 2),
                "regions": comps[:10],
                "analysis_scale": f["scale"],
            },
            media_type="image",
        )

    except Exception as e:
        return AnalysisResult.error("ELA", str(e))
