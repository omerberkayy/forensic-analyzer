"""Paket 5 - Otomatik PDF adli inceleme raporu (reportlab)."""
import io
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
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

from report import integrity

# DejaVuSans matplotlib ile birlikte gelir: repoya font eklemeye gerek yok.
_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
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
    "manipulated": "Manipüle / AI üretimi",
    "inconclusive": "Sonuç çıkarılamadı",
    "error": "Analiz hatası",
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
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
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
        canvas.drawString(2 * cm, 1.2 * cm, f"{report_no} · Ders projesi, kurgusal vaka")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Sayfa {doc.page}")
        canvas.restoreState()
    return draw


def generate_report(info: dict, results: dict, overall: dict) -> bytes:
    """ui/summary_tab.py bu fonksiyonu çağırır; PDF baytlarını döndürür."""
    record = integrity.analyze(info["bytes"], info["name"], info.get("uploaded_at"))
    d = record.details
    now = integrity.utc_now()
    report_no = f"RPR-{now[:10].replace('-', '')}-{d['sha256'][:8].upper()}"

    # 1) Özet
    score = overall.get("score")
    verdict = getattr(overall.get("verdict"), "value", "inconclusive")
    if score is None:
        verdict = "inconclusive"
    story = [_p("Dijital Delil Adli İnceleme Raporu", TITLE),
             _p("1. Vaka ve Rapor Özeti", H1),
             _table([
                 ["Rapor numarası", report_no],
                 ["İnceleme tarihi", now],
                 ["Genel risk skoru", "Hesaplanamadı" if score is None else
                  f"%{score * 100:.0f} ({overall.get('level', '-')})"],
                 ["Nihai karar", VERDICT_TR[verdict]],
                 ["Yöntemler arası uyum", overall.get("agreement_label", "-")],
             ], [5 * cm, 12 * cm])]
    story += [_p(f"Uyarı: {n}") for n in overall.get("notes", [])]

    # 2) Bütünlük
    match = info.get("sha256") in (None, d["sha256"])
    story += [_p("2. Delil Bütünlük Kaydı", H1),
              _table([
                  ["Dosya adı", d["filename"]],
                  ["Boyut", f"{d['size_bytes']} bayt ({d['size_bytes'] / 1024:.1f} KB)"],
                  ["Uzantı", d["extension"]],
                  ["Yükleme zamanı", d["recorded_at_utc"]],
                  ["SHA-256", d["sha256"]],
                  ["Yükleme özetiyle karşılaştırma",
                   "Eşleşiyor" if match else "EŞLEŞMİYOR, delil bütünlüğünü kontrol edin"],
              ], [5 * cm, 12 * cm])]

    if info.get("media_type") == "image":
        try:
            photo = ImageOps.exif_transpose(PILImage.open(io.BytesIO(info["bytes"])))
            story.append(KeepTogether([_p("İncelenen görüntü", H2),
                                       _to_image(photo, max_h=8 * cm)]))
        except Exception as e:
            story.append(_p(f"İncelenen görüntü eklenemedi: {e}"))

    # 3) Yöntem ve bulgular
    story.append(_p("3. Yöntem ve Bulgular", H1))
    if not results:
        story.append(_p("Bu delil için analiz sonucu yok."))
    for name, res in results.items():
        w = overall.get("contributions", {}).get(name, {}).get("weight")
        usable = res.verdict.value not in ("error", "inconclusive")
        story.append(_p(name, H2))
        if name in METHOD_INFO:
            story.append(_p(METHOD_INFO[name]))
        story.append(_table([
            ["Skor (0 gerçek, 1 sahte)", f"{res.score:.2f}" if usable else "-"],
            ["Karar", VERDICT_TR[res.verdict.value]],
            ["Genel skordaki ağırlık", f"%{w * 100:.0f}" if w is not None else "Katılmadı"],
            ["Model", res.details.get("model", "-")],
        ], [5 * cm, 12 * cm]))
        if res.details.get("stub"):
            story.append(_p("DİKKAT: Bu sonuç deneme (stub) verisidir, gerçek analiz değildir."))
        story += [_p(f"• {f}") for f in res.findings]

    # 4) Görseller
    story += [CondPageBreak(12 * cm), _p("4. Görsel Kanıtlar", H1)]
    count = 0
    for name, res in results.items():
        for title, fig in res.figures.items():
            count += 1
            caption = _p(f"Şekil {count}. {name}: {title}", H2)
            try:
                story.append(KeepTogether([caption, _to_image(fig)]))
            except Exception as e:  # tek görsel bozuk diye rapor iptal olmasın
                story += [caption, _p(f"Görsel eklenemedi: {e}")]
    if not count:
        story.append(_p("Analiz modülleri görsel üretmedi."))

    # 5) Sonuç
    used = ", ".join(overall.get("used", [])) or "yok"
    conclusion = ("Geçerli sonuç üreten yöntem olmadığı için değerlendirme yapılamamıştır."
                  if score is None else
                  f"Hesaba katılan yöntemler ({used}) sonucunda genel risk skoru "
                  f"%{score * 100:.0f}, karar ise “{VERDICT_TR[verdict]}” olmuştur.")
    story += [_p("5. Sonuç ve Sınırlılıklar", H1), _p(conclusion),
              _p("Bu rapor bir ön elemedir, kesin kanıt değildir ve uzman görüşünün yerine "
                 "geçmez. Yöntemler hatalı pozitif ve hatalı negatif üretebilir. Düşük skor, "
                 "dosyanın değiştirilmediğini garanti etmez.")]

    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title=f"Adli İnceleme Raporu {report_no}")
    foot = _footer(report_no)
    doc.build(story, onFirstPage=foot, onLaterPages=foot)
    return out.getvalue()
