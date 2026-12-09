# modules/exif_analysis.py  → Paket 2
from core.common import AnalysisResult
from core.stub import fake_result

def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    # TODO Paket 2: EXIF tarih/cihaz/yazılım tutarlılık kontrolleri
    return fake_result("EXIF", file_bytes, "image")