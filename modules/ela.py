from io import BytesIO
from PIL import Image, ImageChops, ImageEnhance
from matplotlib import colormaps
import numpy as np
from core.common import AnalysisResult, Verdict


def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    try:
        original = Image.open(BytesIO(file_bytes))

        if original.format != "JPEG":
            return AnalysisResult(
                method="ELA",
                score=0.0,
                verdict=Verdict.INCONCLUSIVE,
                findings=["ELA için JPEG görüntüsü gereklidir."]
            )

        original = original.convert("RGB")

        qualities = [85, 90, 95]
        threshold = 10

        figures = {"Orijinal Görüntü": original}
        errors = {}
        mask_ratios = {}
        findings = []

        for quality in qualities:

            # Yeniden sıkıştırma
            buffer = BytesIO()
            original.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)

            compressed = Image.open(buffer).convert("RGB")

            # Piksel farklarını hesaplama
            difference = ImageChops.difference(original, compressed)

            # ELA fark görüntüsü
            ela_image = ImageEnhance.Brightness(difference).enhance(15)

            # Piksel farklarının kanal ortalaması
            gray_difference = np.mean(
                np.asarray(difference), axis=2
            )

            # Isı haritası oluşturma
            normalized = np.clip(
                gray_difference * 15 / 255.0, 0, 1
            )

            colored = colormaps["jet"](normalized)

            heatmap = Image.fromarray(
                (colored[:, :, :3] * 255).astype(np.uint8)
            )

            # Yüksek fark bulunan bölgeleri maskeleme
            mask_array = gray_difference > threshold

            mask_image = Image.fromarray(
                mask_array.astype(np.uint8) * 255
            )

            # Maskelenen alanın yüzdesi
            mask_ratio = float(np.mean(mask_array)) * 100

            # Ortalama piksel farkı
            mean_error = float(np.mean(gray_difference))

            errors[str(quality)] = mean_error
            mask_ratios[str(quality)] = mask_ratio

            # Görselleri sonuçlara ekleme
            figures[f"ELA - Kalite {quality}"] = ela_image
            figures[f"Heatmap - Kalite {quality}"] = heatmap
            figures[f"Mask - Kalite {quality}"] = mask_image

            findings.append(
                f"Kalite {quality}: "
                f"Ortalama piksel farkı {mean_error:.2f}, "
                f"Yüksek fark bulunan alan %{mask_ratio:.2f}"
            )

        # Genel normalize edilmiş fark skoru
        score = float(np.mean(list(errors.values()))) / 255.0

        return AnalysisResult(
            method="ELA",
            score=score,
            verdict=Verdict.INCONCLUSIVE,
            findings=findings,
            figures=figures,
            details={
                "jpeg_qualities": qualities,
                "mean_errors": errors,
                "mask_threshold": threshold,
                "mask_ratios": mask_ratios
            },
            media_type="image"
        )

    except Exception as e:
        return AnalysisResult.error("ELA", str(e))