# modules/exif_analysis.py  (Paket 2 - EXIF analizi)
"""
EXIF / üstveri tabanlı sahtecilik ipuçları.

Kontroller:
  1. Düzenleme yazılımı imzası (Software etiketi)
  2. Dosya adı imzası (PSX_, PSFix_, MTXX, removebg, edited ...)
  3. Tarih tutarsızlıkları (çekim / sayısallaştırma / değiştirme / gelecek tarih)
  4. Cihaz bilgisinin eksikliği (Make / Model)
  5. EXIF boyutu ile gerçek görüntü boyutunun uyuşmaması
  6. JPEG nicemleme tablosu (DQT): standart libjpeg tablosu mu?

Skor yönü: 0 = gerçek, 1 = sahte. Hata fırlatmaz, ERROR sonucu döndürür.
NOT: Üstveri kolayca silinir ya da değiştirilir. Bu modül kanıt değil, ipucu üretir.
"""
import io
import re
from datetime import datetime

from PIL import ExifTags, Image

from core.common import AnalysisResult, Verdict, verdict_from_score

METHOD = "EXIF"

# Skor katkıları (toplam 0.10 taban skora eklenir, en fazla 1.0)
BASE_SCORE = 0.10
W_EDITOR_SOFTWARE = 0.45
W_FILENAME_SIGNATURE = 0.25
W_DATE_MODIFIED = 0.25
W_DATE_FUTURE = 0.30
W_DATE_UNPARSEABLE = 0.10
W_DATE_ORIGINAL_MISSING = 0.10
W_NO_DEVICE = 0.15
W_SIZE_MISMATCH = 0.25
W_STANDARD_DQT = 0.10

# Düzenleme yazılımı anahtar sözcükleri (küçük harfle aranır)
EDITOR_KEYWORDS = [
    "photoshop", "adobe", "gimp", "lightroom", "snapseed", "meitu", "picsart",
    "canva", "paint.net", "affinity", "pixlr", "facetune", "touchretouch",
    "photoscape", "fotor", "luminar", "capture one", "darktable", "krita",
    "remove.bg", "removebg", "photo studio", "photoeditor", "retouch",
]

# dosya adı imzaları + yaygın kalıplar
FILENAME_SIGNATURES = [
    "psx_", "psfix_", "mtxx", "removebg", "wipeout", "backgrounderaser",
    "photostudio", "edited", "-edit", "_edit",
]

DATE_FORMAT = "%Y:%m:%d %H:%M:%S"
EXIF_IFD = 0x8769
GPS_IFD = 0x8825

# libjpeg standart parlaklık (luminance) tablosu, satır sırasıyla
_STD_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
]


def _clean(value):
    """st.json / json uyumlu düz Python tipine çevirir."""
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="ignore").strip("\x00")[:200]
        except Exception:
            return f"<{len(value)} bayt>"
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    try:
        return float(value)  # IFDRational
    except Exception:
        return str(value)[:200]


def _parse_date(value):
    if not value:
        return None
    try:
        return datetime.strptime(str(value).strip("\x00 "), DATE_FORMAT)
    except ValueError:
        return None


def _standard_luma_quality(table):
    """Tablo libjpeg standart tablosuna uyuyorsa kalite değerini döndürür."""
    if not table or len(table) != 64:
        return None
    for q in range(1, 101):
        scale = 5000 // q if q < 50 else 200 - 2 * q
        cand = [min(255, max(1, (b * scale + 50) // 100)) for b in _STD_LUMA]
        if list(table) == cand:
            return q
    return None


def _read_exif(img):
    """Ana IFD + Exif IFD + GPS IFD'yi etiket adlarıyla düz sözlüğe çevirir."""
    exif = img.getexif()
    merged = {}
    for tag_id, value in exif.items():
        merged[ExifTags.TAGS.get(tag_id, str(tag_id))] = value
    try:
        for tag_id, value in exif.get_ifd(EXIF_IFD).items():
            merged[ExifTags.TAGS.get(tag_id, str(tag_id))] = value
    except Exception:
        pass
    gps = {}
    try:
        for tag_id, value in exif.get_ifd(GPS_IFD).items():
            gps[ExifTags.GPSTAGS.get(tag_id, str(tag_id))] = value
    except Exception:
        pass
    return merged, gps


def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.load()

        tags, gps = _read_exif(img)
        findings, checks = [], {}
        score = BASE_SCORE
        name_lower = (filename or "").lower()

        # --- Dosya adı imzası (EXIF'ten bağımsız, her dosyada çalışır) ---
        sig = next((s for s in FILENAME_SIGNATURES if s in name_lower), None)
        if sig:
            score += W_FILENAME_SIGNATURE
            findings.append(f"Dosya adı düzenleme uygulaması imzası taşıyor: “{sig}”.")
            checks["filename_signature"] = sig

        # --- JPEG nicemleme tablosu (DQT) ---
        quant = getattr(img, "quantization", None)
        if quant and 0 in quant:
            q = _standard_luma_quality(quant[0])
            checks["dqt_standard_quality"] = q
            if q is not None:
                score += W_STANDARD_DQT
                findings.append(
                    f"JPEG nicemleme tablosu standart libjpeg tablosuyla (kalite {q}) "
                    "birebir aynı. Görüntü bir yazılımdan geçirilip yeniden kaydedilmiş "
                    "olabilir (zayıf ipucu).")

        # --- EXIF yoksa: karar verilemez ---
        if not tags:
            findings.insert(0, "Dosyada EXIF üstverisi bulunamadı. Sosyal medya, mesajlaşma "
                               "uygulamaları ve bazı düzenleme araçları EXIF'i siler; "
                               "bu tek başına sahtecilik kanıtı değildir.")
            no_exif_score = max(0.5, min(score, 1.0))
            return AnalysisResult(
                method=METHOD, score=no_exif_score,
                verdict=verdict_from_score(no_exif_score) if sig else Verdict.INCONCLUSIVE,
                findings=findings,
                details={"exif_var": False, "kontroller": _clean(checks),
                         "format": img.format, "boyut": list(img.size)},
                media_type="image")

        # --- Düzenleme yazılımı ---
        software = str(tags.get("Software", "") or "").strip("\x00 ")
        if software:
            hit = next((k for k in EDITOR_KEYWORDS if k in software.lower()), None)
            if hit:
                score += W_EDITOR_SOFTWARE
                findings.append(f"Software etiketi düzenleme yazılımı gösteriyor: “{software}”.")
                checks["editing_software"] = software
            else:
                findings.append(f"Software etiketi: “{software}” (bilinen bir düzenleme "
                                "aracı değil, cihaz yazılımı olabilir).")

        # --- Cihaz bilgisi ---
        make = str(tags.get("Make", "") or "").strip("\x00 ")
        model = str(tags.get("Model", "") or "").strip("\x00 ")
        if not make and not model:
            score += W_NO_DEVICE
            findings.append("Cihaz markası/modeli (Make/Model) yok; kamera bilgisi silinmiş "
                            "ya da görüntü kamerayla çekilmemiş olabilir.")
        else:
            findings.append(f"Çekim cihazı: {make} {model}".strip())

        # --- Tarihler ---
        original = _parse_date(tags.get("DateTimeOriginal"))
        digitized = _parse_date(tags.get("DateTimeDigitized"))
        modified = _parse_date(tags.get("DateTime"))
        raw_dates = [tags.get(k) for k in ("DateTimeOriginal", "DateTimeDigitized", "DateTime")]

        if any(raw_dates) and not any([original, digitized, modified]):
            score += W_DATE_UNPARSEABLE
            findings.append("Tarih alanları okunamadı ya da standart dışı biçimde.")
        if modified and not original:
            score += W_DATE_ORIGINAL_MISSING
            findings.append("Değiştirilme tarihi var ama çekim tarihi (DateTimeOriginal) yok.")
        if original and modified and abs((modified - original).total_seconds()) > 60:
            score += W_DATE_MODIFIED
            findings.append(
                f"Değiştirilme tarihi ({modified}) çekim tarihinden ({original}) farklı; "
                "dosya çekimden sonra yeniden kaydedilmiş.")
            checks["date_gap_sec"] = int((modified - original).total_seconds())
        now = datetime.now()
        if any(d and d > now for d in (original, digitized, modified)):
            score += W_DATE_FUTURE
            findings.append("Üstveride gelecekte bir tarih var; saat yanlış ya da değer elle yazılmış.")
        if original:
            findings.append(f"Çekim tarihi: {original}.")

        # --- EXIF boyutu ile gerçek boyut ---
        ew, eh = tags.get("ExifImageWidth"), tags.get("ExifImageHeight")
        if ew and eh:
            real = (img.width, img.height)
            if (int(ew), int(eh)) not in (real, real[::-1]):
                score += W_SIZE_MISMATCH
                findings.append(
                    f"EXIF boyutu ({ew}x{eh}) gerçek boyutla ({real[0]}x{real[1]}) uyuşmuyor; "
                    "görüntü kırpılmış ya da yeniden boyutlandırılmış olabilir.")
                checks["size_mismatch"] = [int(ew), int(eh), real[0], real[1]]

        # --- GPS (bilgi amaçlı) ---
        if gps:
            findings.append("Konum (GPS) bilgisi mevcut.")

        if score <= BASE_SCORE + 1e-9:
            findings.append("Belirgin bir üstveri tutarsızlığı bulunamadı. Bu, görüntünün "
                            "değiştirilmediğini garanti etmez; üstveri sonradan yazılabilir.")

        score = min(score, 1.0)
        details = {
            "exif_var": True,
            "etiketler": {k: _clean(v) for k, v in tags.items()
                          if k not in ("MakerNote", "UserComment", "PrintImageMatching")},
            "gps_var": bool(gps),
            "kontroller": _clean(checks),
            "format": img.format,
            "boyut": list(img.size),
        }
        return AnalysisResult(method=METHOD, score=score,
                              verdict=verdict_from_score(score),
                              findings=findings, details=details, media_type="image")

    except Exception as e:  # kural: hata fırlatma
        return AnalysisResult.error(METHOD, str(e), media_type="image")
