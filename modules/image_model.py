# modules/image_model.py → Paket 3: Görüntü yapay zekâ analizi
import io
import time

from PIL import Image, ImageDraw
from transformers import pipeline

from core.common import AnalysisResult, Verdict, verdict_from_score

# Kullanılan hazır model (Hugging Face) ve mimarisi
MODEL_NAME = "dima806/deepfake_vs_real_image_detection"
MODEL_ARCH = "Vision Transformer (ViT)"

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


def _probability_chart(real: float, fake: float) -> Image.Image:
    """Gerçek ve sahte olasılıklarını gösteren basit çubuk grafik."""
    img = Image.new("RGB", (520, 200), "white")
    d = ImageDraw.Draw(img)
    bars = [("Gercek", real, (29, 122, 112)), ("Sahte", fake, (231, 111, 81))]
    for i, (name, p, color) in enumerate(bars):
        y = 40 + i * 80
        d.text((10, y + 14), name, fill="black")
        d.rectangle([90, y, 420, y + 40], outline=(180, 180, 180))
        d.rectangle([90, y, 90 + int(330 * p), y + 40], fill=color)
        d.text((430, y + 14), f"%{p * 100:.1f}", fill="black")
    return img


def analyze_image_ai(image) -> AnalysisResult:
    """image: dosya yolu, dosya nesnesi veya PIL.Image olabilir."""
    start = time.time()
    try:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")

        predictions = _get_classifier()(image, top_k=None)

        # Modelin "sahte" saydığı etiketlerin olasılıklarını topla
        fake_score = sum(p["score"] for p in predictions if _is_fake_label(p["label"]))
        real_score = 1.0 - fake_score
        verdict = verdict_from_score(fake_score)

        findings = [f"Model, görüntünün sahte/AI üretimi olma olasılığını %{fake_score * 100:.1f} hesapladı."]
        if verdict == Verdict.MANIPULATED:
            findings.append("Görüntü yüksek olasılıkla yapay zekâ ile üretilmiş veya manipüle edilmiş.")
        elif verdict == Verdict.SUSPICIOUS:
            findings.append("Sonuç kararsız bölgede, diğer yöntemlerle (ELA, EXIF) birlikte değerlendirilmeli.")
        else:
            findings.append("Model görüntüyü gerçek olarak değerlendirdi.")
        findings.append(
            "Not: Model yapay zekâ ile üretilmiş yüz görüntüleriyle eğitilmiştir. "
            "Fotoğrafa sonradan eklenen montajlar için ELA ve EXIF bulgularına da bakılmalıdır."
        )

        return AnalysisResult(
            method="Image AI",
            score=fake_score,
            verdict=verdict,
            findings=findings,
            figures={"Gerçek / Sahte olasılığı": _probability_chart(real_score, fake_score)},
            details={
                "model": MODEL_NAME,
                "mimari": MODEL_ARCH,
                "predictions": {p["label"]: round(p["score"], 4) for p in predictions},
            },
            media_type="image",
            elapsed_sec=round(time.time() - start, 2),
        )
    except Exception as e:
        return AnalysisResult.error("Image AI", str(e))


def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    """Arayüzün (ui/components.py) çağırdığı fonksiyon: baytları açıp analiz eder."""
    return analyze_image_ai(io.BytesIO(file_bytes))
