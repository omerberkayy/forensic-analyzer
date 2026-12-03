from core.common import AnalysisResult, verdict_from_score

METHOD_NAME = "Audio AI"


def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    # TODO Paket 4: gerçek ses deepfake tespiti
    try:
        score = 0.5
        return AnalysisResult(
            method=METHOD_NAME,
            score=score,
            verdict=verdict_from_score(score),
            findings=["(STUB) Henüz uygulanmadı"],
            media_type="audio",
        )
    except Exception as e:
        return AnalysisResult.error(METHOD_NAME, str(e), media_type="audio")