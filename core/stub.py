# core/stub.py
import hashlib
from core.common import AnalysisResult, verdict_from_score


def fake_result(method: str, file_bytes: bytes,
                media_type: str = "image") -> AnalysisResult:
    """Gerçek analiz yazılana kadar sahte ama tutarlı sonuç üretir."""
    h = hashlib.sha256(file_bytes + method.encode()).digest()
    score = h[0] / 255          # 0-1 arası, dosyaya göre sabit
    return AnalysisResult(
        method=method,
        score=score,
        verdict=verdict_from_score(score),
        findings=[f"(STUB) {method} henüz uygulanmadı, skor sahte."],
        details={"stub": True, "size_bytes": len(file_bytes)},
        media_type=media_type,
    )