import hashlib
import io

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from core.common import AnalysisResult, Verdict
from core.risk import compute_overall
from report import integrity
from report.pdf_report import generate_report


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), "gray").save(buf, "JPEG")
    return buf.getvalue()


def _info(data):
    return {"name": "delil_ğüşİöç.jpg", "bytes": data, "media_type": "image",
            "sha256": hashlib.sha256(data).hexdigest(), "size": len(data),
            "uploaded_at": "2026-12-22 10:00:00 UTC"}


def test_integrity():
    res = integrity.analyze(b"abc", "a.wav")
    assert res.details["sha256"] == hashlib.sha256(b"abc").hexdigest()
    assert res.details["size_bytes"] == 3
    assert res.media_type == "audio"
    assert res.verdict == Verdict.INCONCLUSIVE


def test_report_with_all_figure_types():
    data = _jpeg()
    fig = Figure()
    fig.subplots().plot([0, 1])
    results = {
        "ELA": AnalysisResult("ELA", 0.8, Verdict.MANIPULATED, ["Şüpheli <bölge> & iz"],
                              {"PIL": Image.new("L", (50, 50)), "Grafik": fig,
                               "Dizi": np.random.rand(40, 60)}),
        "EXIF": AnalysisResult.error("EXIF", "okunamadı"),
    }
    pdf = generate_report(_info(data), results, compute_overall(results, "image"))
    assert pdf.startswith(b"%PDF")


def test_report_without_valid_result():
    results = {"ELA": AnalysisResult.error("ELA", "x")}
    pdf = generate_report(_info(_jpeg()), results, compute_overall(results, "image"))
    assert pdf.startswith(b"%PDF")


def test_report_overall_optional_and_never_raises():
    assert generate_report(_info(_jpeg()), {}).startswith(b"%PDF")
    assert generate_report({}, None).startswith(b"%PDF")
    assert generate_report(None, {"ELA": "bozuk"}).startswith(b"%PDF")


def test_report_sections_turkish_and_long_text():
    import pytest

    pypdf = pytest.importorskip("pypdf")

    res = AnalysisResult("Audio AI", 0.9, Verdict.MANIPULATED, ["şğıİöüç " * 2000],
                         details={"model": "deneme-modeli", "uzun": "x" * 9000},
                         media_type="audio")
    info = {"name": "ses.wav", "media_type": "audio", "sha256": "abcdef1234567890"}
    pdf = generate_report(info, {"Audio AI": res}, {})
    text = "".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    for part in ["ABCDEF12", "1. Künye", "3. Yönetici Özeti", "7. Ek", "8. Sorumluluk Notu",
                 "şğıİöüç", "deneme-modeli"]:
        assert part in text
    assert "oluşturulamadı" not in text
    assert "kesin sahte" not in text.lower()
