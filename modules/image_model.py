# modules/image_model.py    → Paket 3
from core.common import AnalysisResult
from core.stub import fake_result

def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    # TODO Paket 3: Hugging Face deepfake/CNN modeli, olasılık döndür
    return fake_result("Image AI", file_bytes, "image")