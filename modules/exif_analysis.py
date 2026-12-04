from io import BytesIO
from datetime import datetime
from PIL import Image, ExifTags
from core.common import AnalysisResult, Verdict


def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    try:
        image = Image.open(BytesIO(file_bytes))
        exif_data = image.getexif()

        metadata = {}
        findings = []
        anomalies = []

        # EXIF bilgilerinin okunması
        for tag_id, value in exif_data.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))

            if tag_name not in ["GPSInfo", "ExifOffset"]:
                metadata[tag_name] = str(value)

        # Ayrıntılı EXIF bilgilerinin okunması
        exif_ifd = exif_data.get_ifd(34665)

        for tag_id, value in exif_ifd.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            metadata[tag_name] = str(value)

        # Temel görüntü bilgileri
        details = {
            "filename": filename,
            "format": image.format,
            "width": image.width,
            "height": image.height,
            "exif_present": bool(exif_data),
            "metadata": metadata
        }

        # EXIF varlık kontrolü
        if not exif_data:
            findings.append("EXIF metadata bilgisi bulunamadı.")
            findings.append(
                "EXIF bilgilerinin bulunmaması tek başına "
                "manipülasyon kanıtı değildir."
            )

            return AnalysisResult(
                method="EXIF",
                score=0.0,
                verdict=Verdict.INCONCLUSIVE,
                findings=findings,
                details=details,
                media_type="image"
            )

        # Kamera bilgileri
        make = metadata.get("Make", "Bilinmiyor")
        model = metadata.get("Model", "Bilinmiyor")

        findings.append(f"Kamera markası: {make}")
        findings.append(f"Kamera modeli: {model}")

        if make == "Bilinmiyor" or model == "Bilinmiyor":
            findings.append("Kamera bilgileri eksik.")

        # Yazılım kontrolü
        software = metadata.get("Software", "")
        findings.append(
            f"Yazılım: {software or 'Belirtilmemiş'}"
        )

        editing_tools = [
            "photoshop",
            "gimp",
            "lightroom",
            "snapseed",
            "paint.net",
            "picsart",
            "canva"
        ]

        if any(tool in software.lower() for tool in editing_tools):
            anomalies.append(
                f"Görüntü düzenleme yazılımı izi: {software}"
            )

        # Tarih bilgileri
        original_date = metadata.get("DateTimeOriginal")
        modified_date = metadata.get("DateTime")

        findings.append(
            f"Çekim tarihi: {original_date or 'Bulunamadı'}"
        )

        findings.append(
            f"Değiştirilme tarihi: {modified_date or 'Bulunamadı'}"
        )

        if original_date and modified_date:
            try:
                original_time = datetime.strptime(
                    original_date, "%Y:%m:%d %H:%M:%S"
                )

                modified_time = datetime.strptime(
                    modified_date, "%Y:%m:%d %H:%M:%S"
                )

                if modified_time < original_time:
                    anomalies.append(
                        "Değiştirilme tarihi çekim tarihinden önce."
                    )

                elif modified_time > original_time:
                    findings.append(
                        "Çekim ve değiştirilme tarihleri farklı."
                    )

            except ValueError:
                anomalies.append("EXIF tarih formatı geçersiz.")

        # GPS bilgisi kontrolü
        gps_present = bool(exif_data.get_ifd(34853))

        findings.append(
            "GPS bilgisi mevcut."
            if gps_present
            else "GPS bilgisi bulunamadı."
        )

        # Görüntü boyutu kontrolü
        exif_width = metadata.get("ExifImageWidth")
        exif_height = metadata.get("ExifImageHeight")

        if exif_width and exif_height:
            if (
                exif_width != str(image.width)
                or exif_height != str(image.height)
            ):
                anomalies.append(
                    "EXIF boyutları ile gerçek görüntü "
                    "boyutları farklı."
                )

        # Bulgular ve anomali skoru
        findings.extend(anomalies)

        if not anomalies:
            findings.append(
                "Kontrol edilen alanlarda belirgin "
                "metadata anomalisi bulunamadı."
            )

        score = min(len(anomalies) / 4.0, 1.0)

        verdict = (
            Verdict.SUSPICIOUS
            if anomalies
            else Verdict.INCONCLUSIVE
        )

        details.update({
            "camera_make": make,
            "camera_model": model,
            "software": software,
            "original_date": original_date,
            "modified_date": modified_date,
            "gps_present": gps_present,
            "anomalies": anomalies,
            "anomaly_count": len(anomalies),
            "score_type": "heuristic_anomaly_score"
        })

        findings.append(
            "EXIF bulguları tek başına manipülasyon kanıtı değildir."
        )

        return AnalysisResult(
            method="EXIF",
            score=score,
            verdict=verdict,
            findings=findings,
            details=details,
            media_type="image"
        )

    except Exception as e:
        return AnalysisResult.error("EXIF", str(e))