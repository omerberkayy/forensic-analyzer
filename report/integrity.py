"""Paket 5 - Delil bütünlüğü: SHA-256 özeti, boyut, uzantı ve UTC zaman kaydı."""
import hashlib
from datetime import datetime, timezone
from pathlib import Path

from core.common import AnalysisResult, Verdict
from core.utils import detect_media_type

METHOD = "Integrity"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def analyze(file_bytes: bytes, filename: str, uploaded_at: str | None = None) -> AnalysisResult:
    """Ortak sonuç formatında bütünlük kaydı döndürür.

    Hash, dosyanın gerçek mi sahte mi olduğunu göstermez; bu yüzden karar
    INCONCLUSIVE'dir ve genel risk skoruna katılmamalıdır.
    """
    try:
        media = detect_media_type(filename) or "unknown"
        details = {
            "filename": filename,
            "extension": Path(filename).suffix.lower(),
            "size_bytes": len(file_bytes),
            "sha256": hashlib.sha256(file_bytes).hexdigest(),
            "recorded_at_utc": uploaded_at or utc_now(),
        }
        return AnalysisResult(
            method=METHOD, score=0.0, verdict=Verdict.INCONCLUSIVE,
            findings=[
                f"SHA-256 özeti kaydedildi: {details['sha256']}",
                "Özet, dosyanın bu kayıttan sonra değişip değişmediğini doğrular; "
                "içeriğin gerçek olduğunu göstermez.",
            ],
            details=details, media_type=media)
    except Exception as e:
        return AnalysisResult.error(METHOD, str(e))
