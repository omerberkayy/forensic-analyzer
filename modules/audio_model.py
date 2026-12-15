# modules/audio_model.py
# Paket 4 - Ses Analizi: sesin gerçek mi yoksa yapay zekâ ile mi üretildiğini tahmin eder.
import io
import time

import librosa
import numpy as np

from core.common import AnalysisResult, Verdict

METHOD_NAME = "Audio AI"
TARGET_SR = 16000                                  # model 16 kHz ses bekliyor
MIN_SEC = 1.0                                      # bundan kısa ses analiz edilmez
SUPPORTED_EXT = (".wav", ".mp3", ".flac", ".ogg")  # kabul edilen dosya türleri


def _load_audio(file_bytes: bytes) -> np.ndarray:
    """Yüklenen dosyayı 16 kHz, mono, -1 ile 1 arası sayı dizisine çevirir."""
    audio, _ = librosa.load(io.BytesIO(file_bytes), sr=TARGET_SR, mono=True)
    return audio.astype(np.float32)


def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    t0 = time.time()
    try:
        # 1) Dosya türü kontrolü
        if not filename.lower().endswith(SUPPORTED_EXT):
            return AnalysisResult.error(
                METHOD_NAME,
                f"Desteklenmeyen dosya türü. Desteklenenler: {', '.join(SUPPORTED_EXT)}",
                media_type="audio")

        # 2) Ön işleme: 16 kHz, mono
        audio = _load_audio(file_bytes)
        duration = len(audio) / TARGET_SR

        # 3) Süre kontrolü
        if duration < MIN_SEC:
            return AnalysisResult.error(
                METHOD_NAME,
                f"Ses çok kısa ({duration:.2f} sn), en az {MIN_SEC:.0f} sn gerekli.",
                media_type="audio")

        # TODO Adım 3: modelle sahte olma olasılığını hesapla
        return AnalysisResult(
            method=METHOD_NAME,
            score=0.5,
            verdict=Verdict.INCONCLUSIVE,
            findings=[f"Ses yüklendi: {duration:.2f} sn, {TARGET_SR} Hz, mono.",
                      "Yapay zekâ modeli henüz eklenmedi."],
            details={"sampling_rate": TARGET_SR,
                     "duration_sec": round(duration, 2),
                     "num_samples": len(audio)},
            media_type="audio",
            elapsed_sec=round(time.time() - t0, 2),
        )

    except Exception as e:
        return AnalysisResult.error(METHOD_NAME, str(e), media_type="audio")