import io
from datetime import datetime, timedelta

import pytest
from PIL import Image

from core.common import AnalysisResult, Verdict
from modules import exif_analysis

DATE = "%Y:%m:%d %H:%M:%S"


def make_jpeg(software=None, make=None, model=None, original=None, modified=None,
              size=(200, 120), quality=90, exif_size=None):
    """Bellekte, istenen EXIF alanlarıyla JPEG üretir."""
    img = Image.new("RGB", size, (120, 160, 200))
    exif = Image.Exif()
    if software: exif[305] = software
    if make: exif[271] = make
    if model: exif[272] = model
    if modified: exif[306] = modified
    ifd = {}
    if original: ifd[36867] = original
    if exif_size: ifd[40962], ifd[40963] = exif_size
    if ifd: exif[0x8769] = ifd
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, exif=exif if len(exif) else None)
    return buf.getvalue()


def clean_camera(**kw):
    t = "2024:05:01 10:00:00"
    base = dict(make="Samsung", model="SM-G970F", software="G970FXXU9",
                original=t, modified=t)
    base.update(kw)
    return make_jpeg(**base)


def test_clean_photo_is_authentic():
    r = exif_analysis.analyze(clean_camera(), "IMG_0001.jpg")
    assert isinstance(r, AnalysisResult) and r.method == "EXIF"
    assert r.verdict == Verdict.AUTHENTIC and r.score < 0.35


def test_photoshop_software_raises_score():
    r = exif_analysis.analyze(clean_camera(software="Adobe Photoshop 25.0"), "IMG_0001.jpg")
    assert r.score >= 0.5
    assert any("Photoshop" in f for f in r.findings)


def test_modified_after_capture_is_flagged():
    r = exif_analysis.analyze(clean_camera(modified="2024:06:15 18:30:00"), "a.jpg")
    assert any("yeniden kaydedilmiş" in f for f in r.findings)


def test_future_date_flagged():
    future = (datetime.now() + timedelta(days=400)).strftime(DATE)
    r = exif_analysis.analyze(clean_camera(original=future, modified=future), "a.jpg")
    assert any("gelecekte" in f for f in r.findings)


def test_filename_signature_flagged():
    r = exif_analysis.analyze(clean_camera(), "PSX_20240501_101010.jpg")
    assert any("imzası" in f for f in r.findings)


def test_size_mismatch_flagged():
    r = exif_analysis.analyze(clean_camera(exif_size=(4032, 3024)), "a.jpg")
    assert any("uyuşmuyor" in f for f in r.findings)


def test_no_exif_is_inconclusive_not_error():
    buf = io.BytesIO(); Image.new("RGB", (50, 50)).save(buf, "PNG")
    r = exif_analysis.analyze(buf.getvalue(), "plain.png")
    assert r.verdict == Verdict.INCONCLUSIVE


def test_details_are_json_serializable():
    import json
    r = exif_analysis.analyze(clean_camera(), "a.jpg")
    json.dumps(r.details)


@pytest.mark.parametrize("bad", [b"", b"not-a-real-file", b"\xff\xd8\xff garbage"])
def test_garbage_returns_error_not_exception(bad):
    r = exif_analysis.analyze(bad, "bad.jpg")
    assert isinstance(r, AnalysisResult) and r.verdict == Verdict.ERROR
