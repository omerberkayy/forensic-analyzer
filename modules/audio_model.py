# modules/audio_model.py    → Paket 4
from core.common import AnalysisResult
from core.stub import fake_result

def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    # TODO Paket 4: AI ses tespit modeli + spektrogram
    return fake_result("Audio AI", file_bytes, "audio")