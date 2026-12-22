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
