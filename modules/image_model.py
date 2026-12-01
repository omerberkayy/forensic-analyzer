# modules/image_model.py
import time

from PIL import Image
from transformers import pipeline

from core.common import AnalysisResult, Verdict, verdict_from_score

# Kullanılacak hazır model (Hugging Face). İstersen sadece bu satırı değiştirip başka model deneyebilirsin.
MODEL_NAME = "dima806/deepfake_vs_real_image_detection"

_classifier = None  # model sadece bir kere yüklensin diye


def _get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = pipeline("image-classification", model=MODEL_NAME)
    return _classifier


def _is_fake_label(label: str) -> bool:
    label = label.lower()
    if "real" in label or "human" in label or "authentic" in label:
        return False
    return any(k in label for k in ("fake", "artificial", "ai", "generated"))


def analyze_image_ai(image) -> AnalysisResult:
    """image: dosya yolu, dosya nesnesi (Streamlit yüklemesi) veya PIL.Image olabilir."""
    start = time.time()
    try:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")

        predictions = _get_classifier()(image, top_k=None)

        # Modelin "sahte" saydığı etiketlerin olasılıklarını topla
        fake_score = sum(p["score"] for p in predictions if _is_fake_label(p["label"]))
        verdict = verdict_from_score(fake_score)

        findings = [f"Model, görüntünün sahte/AI üretimi olma olasılığını %{fake_score * 100:.1f} hesapladı."]
        if verdict == Verdict.MANIPULATED:
            findings.append("Görüntü yüksek olasılıkla yapay zekâ ile üretilmiş veya manipüle edilmiş.")
        elif verdict == Verdict.SUSPICIOUS:
            findings.append("Sonuç kararsız bölgede, diğer yöntemlerle (ELA, EXIF) birlikte değerlendirilmeli.")
        else:
            findings.append("Model görüntüyü gerçek olarak değerlendirdi.")

        return AnalysisResult(
            method="Image AI",
            score=fake_score,
            verdict=verdict,
            findings=findings,
            details={
                "model": MODEL_NAME,
                "predictions": {p["label"]: round(p["score"], 4) for p in predictions},
            },
            media_type="image",
            elapsed_sec=round(time.time() - start, 2),
        )
    except Exception as e:
        return AnalysisResult.error("Image AI", str(e))