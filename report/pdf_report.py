"""Paket 5 - Otomatik PDF adli inceleme raporu (reportlab)."""
import io
import platform
from importlib import metadata
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from core.risk import WEIGHTS, compute_overall
from report import integrity

_FONT_DIR = Path(__file__).resolve().parent / "fonts"   # lisans: LICENSE_DEJAVU
pdfmetrics.registerFont(TTFont("DejaVu", str(_FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(_FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold",
                              italic="DejaVu", boldItalic="DejaVu-Bold")

BODY = ParagraphStyle("body", fontName="DejaVu", fontSize=9, leading=13, spaceAfter=3)
CELL = ParagraphStyle("cell", parent=BODY, spaceAfter=0, wordWrap="CJK")  # uzun hash taşmasın
TITLE = ParagraphStyle("title", parent=BODY, fontName="DejaVu-Bold", fontSize=16,
                       leading=20, spaceAfter=10)
H1 = ParagraphStyle("h1", parent=BODY, fontName="DejaVu-Bold", fontSize=12, leading=16,
                    spaceBefore=10, spaceAfter=6, keepWithNext=True)
H2 = ParagraphStyle("h2", parent=H1, fontSize=10, leading=14, spaceBefore=6)

VERDICT_TR = {
    "authentic": "Gerçek görünüyor",
    "suspicious": "Şüpheli",
    "manipulated": "Manipülasyon / yapay üretim belirtisi bulundu",
    "inconclusive": "Sonuç çıkarılamadı",
    "error": "Analiz hatası",
}

APP_NAME = "Dijital Delil Sahtecilik Tespit Sistemi"
APP_VERSION = "1.0"
CASE_NO = "VAKA-2026/01 (kurgusal)"
LIBRARIES = ["streamlit", "pillow", "numpy", "scipy", "matplotlib", "transformers",
             "torch", "librosa", "av", "reportlab"]

# Kaynak: results/metrics.json ve evaluation/results/ozet.csv. Testler yenilenirse güncelleyin.
ERROR_RATES = {
    "ELA": "Sentetik testte (250 gerçek, 250 sahte) AUC 0,68. 0,35 eşiğinde duyarlılık %22, "
           "kesinlik %74; sahtelerin çoğu kaçabilir.",
    "EXIF": "Ölçülmüş bir hata oranı yok; kural tabanlı bir kontroldür.",
    "Image AI": "Bu projede ölçülmüş hata oranı henüz yok.",
    "Audio AI": "In-the-Wild'dan 194 kayıtta (en yüksek parça yöntemi) doğruluk %77, "
                "kesinlik %75, duyarlılık %85, EER %23.",
}

METHOD_INFO = {
    "ELA": "JPEG yeniden sıkıştırma farkından, çevresinden ayrışan bölgeleri arar. "
           "Yalnızca JPEG dosyalarda anlamlıdır ve sahte bölgeleri kaçırabilir.",
    "EXIF": "Dosya üstverisindeki tarih, cihaz ve yazılım bilgilerinin tutarlılığını "
            "denetler. Üstveri silinebilir veya sonradan yazılabilir.",
    "Image AI": "Hazır bir sınıflandırma modeliyle görüntünün yapay üretim olasılığını "
                "tahmin eder. Yüz görüntülerine odaklıdır.",
    "Audio AI": "Sesi parçalara bölüp hazır bir modelle yapay üretim olasılığını tahmin "
                "eder. Görmediği üretim yöntemlerinde yanılabilir.",
}


def _p(text, style=BODY) -> Paragraph:
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def _table(rows, widths, header=False) -> Table:
    t = Table([[_p(c, CELL) for c in row] for row in rows], colWidths=widths,
              repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
             ("VALIGN", (0, 0), (-1, -1), "TOP")]
    shade = (0, 0, -1, 0) if header else (0, 0, 0, -1)
    style.append(("BACKGROUND", shade[:2], shade[2:], colors.HexColor("#e8edf3")))
    t.setStyle(TableStyle(style))
    return t


def _to_image(fig, max_w=16 * cm, max_h=10 * cm) -> Image:
    """PIL.Image, matplotlib Figure veya numpy dizisini PDF görseline çevirir."""
    buf = io.BytesIO()
    if hasattr(fig, "savefig"):
        try:
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        finally:
            plt.close(fig)
    else:
        if isinstance(fig, np.ndarray):
            arr = fig
            if arr.dtype != np.uint8:
                arr = arr.astype(float)
                if arr.max() <= 1.0:
                    arr = arr * 255
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            fig = PILImage.fromarray(arr)
        img = fig.convert("RGB")
        img.thumbnail((1600, 1600))  # kopya üzerinde; PDF boyutu küçük kalsın
        img.save(buf, format="PNG")
    buf.seek(0)
    w, h = PILImage.open(buf).size
    buf.seek(0)
    scale = min(max_w / w, max_h / h)
    return Image(buf, width=w * scale, height=h * scale)


def _footer(report_no):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("DejaVu", 7)
        canvas.drawString(2 * cm, 1.2 * cm, f"{report_no} · Ön eleme aracı, kesin kanıt değildir")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Sayfa {doc.page}")
        canvas.restoreState()
    return draw


def _level_comment(overall: dict) -> str:
    if overall.get("score") is None:
        return ("Geçerli bir analiz sonucu olmadığı için risk değerlendirmesi yapılamamıştır. "
                "Dosyanın uzman tarafından incelenmesi önerilir.")
    first = {
        "Düşük": "Kullanılan yöntemler belirgin bir manipülasyon belirtisi göstermemiştir.",
        "Orta": "Bazı bulgular şüphe uyandırmaktadır.",
        "Yüksek": "Manipülasyon belirtisi bulunmuştur ve delil yüksek risklidir.",
    }.get(overall.get("level"), "Sonuç belirsizdir.")
    n = len(overall.get("used", []))
    return (f"{first} Değerlendirme {n} yönteme dayanmaktadır. "
            "Karar vermeden önce uzman incelemesi önerilir.")


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "kurulu değil"


def _short(value) -> str:
    text = str(value)
    return text if len(text) <= 200 else text[:200] + " …"


def _build_report(file_info: dict, results: dict, overall: dict) -> bytes:
    sha = str(file_info.get("sha256") or "-")
    name = str(file_info.get("name") or "-")
    size = file_info.get("size")
    media = file_info.get("media_type")
    now = integrity.utc_now()
    report_no = sha[:8].upper()
    expected = list(WEIGHTS.get(media, {}))
    names = expected + [n for n in results if n not in expected]

    # 1) Künye
    story = [_p("Dijital Delil Adli İnceleme Raporu", TITLE),
             _p("1. Künye", H1),
             _table([["Rapor numarası", report_no], ["Oluşturma tarihi", now],
                     ["Vaka numarası", CASE_NO], ["Uygulama", f"{APP_NAME} {APP_VERSION}"]],
                    [5 * cm, 12 * cm])]

    # 2) Delil bilgisi (değerler file_info'dan okunur, yeniden hesaplanmaz)
    story += [_p("2. Delil Bilgisi", H1),
              _table([
                  ["Dosya adı", name],
                  ["Dosya türü", f"{ {'image': 'Görüntü', 'audio': 'Ses'}.get(media, '-')} "
                                 f"({Path(name).suffix.lower() or '-'})"],
                  ["Boyut", "-" if size is None else f"{size} bayt ({size / 1024:.1f} KB)"],
                  ["SHA-256", sha],
                  ["Yükleme zamanı", file_info.get("uploaded_at", "-")],
              ], [5 * cm, 12 * cm])]
    if media == "image":
        try:
            photo = ImageOps.exif_transpose(PILImage.open(io.BytesIO(file_info["bytes"])))
            story.append(KeepTogether([_p("Küçük önizleme", H2),
                                       _to_image(photo, max_w=7 * cm, max_h=5 * cm)]))
        except Exception:
            story.append(_p("Önizleme eklenemedi."))
    elif media == "audio":
        audio = results.get("Audio AI")
        spec = audio.figures.get("Mel Spektrogram") if audio else None
        try:
            story.append(KeepTogether([_p("Spektrogram", H2), _to_image(spec, max_h=6 * cm)]))
        except Exception:
            story.append(_p("Spektrogram yok: ses analizi yapılmadı veya görsel üretilemedi."))

    # 3) Yönetici özeti
    score = overall.get("score")
    story += [_p("3. Yönetici Özeti", H1),
              _table([
                  ["Genel risk skoru", "Hesaplanamadı" if score is None else f"%{score * 100:.0f}"],
                  ["Risk seviyesi", overall.get("level", "Yeterli veri yok")],
                  ["Yöntemler arası uyum", overall.get("agreement_label", "-")],
              ], [5 * cm, 12 * cm]),
              Spacer(1, 6), _p(_level_comment(overall))]

    # 4) Yöntem bazlı bulgular ve görseller
    story.append(_p("4. Yöntem Bazlı Bulgular", H1))
    if not names:
        story.append(_p("Analiz yapılmadı."))
    count = 0
    for method in names:
        res = results.get(method)
        story += [CondPageBreak(4 * cm), _p(method, H2)]
        if res is None:
            story.append(_p("Analiz yapılmadı."))
            continue
        if res.verdict.value == "error":
            story.append(_p("Analiz yapılmadı (modül hata verdi)."))
            story += [_p(f"• {f}") for f in res.findings]
            continue
        story.append(_table([
            ["Skor (0 gerçek, 1 sahte)",
             "-" if res.verdict.value == "inconclusive" else f"{res.score:.2f}"],
            ["Karar", VERDICT_TR[res.verdict.value]],
            ["Süre", "-" if res.elapsed_sec is None else f"{res.elapsed_sec} sn"],
        ], [5 * cm, 12 * cm]))
        if res.details.get("stub"):
            story.append(_p("DİKKAT: Deneme (stub) verisi, gerçek analiz değildir."))
        story += [_p(f"• {f}") for f in res.findings]
        for title, fig in res.figures.items():
            count += 1
            caption = _p(f"Şekil {count}. {method}: {title}", H2)
            try:
                story.append(KeepTogether([caption, _to_image(fig)]))
            except Exception as e:  # tek görsel bozuk diye rapor iptal olmasın
                story += [caption, _p(f"Görsel eklenemedi: {e}")]

    # 5) Yöntemler ve sınırlılıklar
    story += [CondPageBreak(6 * cm), _p("5. Kullanılan Yöntemler ve Sınırlılıklar", H1)]
    for method in names:
        res = results.get(method)
        model = res.details.get("model") if res else None
        story += [_p(method, H2), _p(METHOD_INFO.get(method, "Açıklama tanımlanmamış."))]
        if method.endswith("AI"):
            story.append(_p(f"Model: {model or 'bilgi yok (analiz yapılmadı)'}"))
        story.append(_p(f"Bilinen hata payı: {ERROR_RATES.get(method, 'bilinmiyor')}"))

    # 6) Sonuç
    verdict = "inconclusive" if score is None else getattr(
        overall.get("verdict"), "value", "inconclusive")
    story += [CondPageBreak(4 * cm), _p("6. Sonuç", H1),
              _p(f"Genel değerlendirme: {VERDICT_TR[verdict]}."),
              _p(_level_comment(overall))]
    skipped = [n for n in names if n not in overall.get("used", [])]
    if skipped:
        story.append(_p(f"Hesaba katılmayan modüller: {', '.join(skipped)}."))
    stubs = [n for n, r in results.items() if r.details.get("stub")]
    if stubs:
        story.append(_p(f"Stub (deneme) verisi kullanan modüller: {', '.join(stubs)}."))
    story += [_p(f"Uyarı: {n}") for n in overall.get("notes", [])]

    # 7) Ek
    story += [CondPageBreak(5 * cm), _p("7. Ek: Teknik Değerler ve Sürümler", H1)]
    for method, res in results.items():
        rows = [[k, _short(v)] for k, v in res.details.items()]
        if rows:
            story += [_p(method, H2), _table(rows, [5 * cm, 12 * cm])]
    versions = [["Uygulama", APP_VERSION], ["Python", platform.python_version()]]
    versions += [[lib, _version(lib)] for lib in LIBRARIES]
    story += [_p("Sürümler", H2), _table(versions, [5 * cm, 12 * cm])]

    # 8) Sorumluluk notu
    story += [CondPageBreak(3 * cm), _p("8. Sorumluluk Notu", H1),
              _p("Bu sistem bir ön eleme aracıdır; sonuçlar kesin kanıt değildir ve uzman "
                 "görüşünün yerine geçmez. Yöntemler hatalı pozitif ve hatalı negatif üretebilir. "
                 "Düşük skor, dosyanın değiştirilmediğini garanti etmez.")]

    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title=f"Adli İnceleme Raporu {report_no}")
    foot = _footer(report_no)
    doc.build(story, onFirstPage=foot, onLaterPages=foot)
    return out.getvalue()


def _fallback_report(file_info, message: str) -> bytes:
    """Asıl rapor oluşturulamazsa hatayı ve delil özetini içeren kısa PDF."""
    info = file_info if isinstance(file_info, dict) else {}
    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4).build([
        _p("Rapor tam olarak oluşturulamadı", TITLE),
        _p(f"Hata: {message}"),
        _p(f"SHA-256: {info.get('sha256', '-')}"),
        _p(f"Yükleme zamanı: {info.get('uploaded_at', '-')}"),
    ])
    return out.getvalue()


def generate_report(file_info: dict, results: dict, overall: dict | None = None) -> bytes:
    """PDF'i bayt olarak döndürür. Diske yazmaz, hata fırlatmaz."""
    try:
        results = results or {}
        if overall is None:
            overall = compute_overall(results, file_info.get("media_type"))
        return _build_report(file_info, results, overall)
    except Exception as e:
        return _fallback_report(file_info, f"{type(e).__name__}: {e}")
