# modules/audio_model.py
# Paket 4 - Ses Analizi: sesin gerçek mi yoksa yapay zekâ ile mi üretildiğini tahmin eder.
import io
import time

import librosa
import librosa.display                     # YENİ (Adım 2)
import matplotlib                          # YENİ (Adım 2)
matplotlib.use("Agg")                      # YENİ (Adım 2): pencere açmadan çiz
import matplotlib.pyplot as plt            # YENİ (Adım 2)
import numpy as np

from core.common import AnalysisResult, Verdict

METHOD_NAME = "Audio AI"
TARGET_SR = 16000                                  # model 16 kHz ses bekliyor
MIN_SEC = 1.0                                      # bundan kısa ses analiz edilmez
SUPPORTED_EXT = (".wav", ".mp3", ".flac", ".ogg")  # kabul edilen dosya türleri

# YENİ (Adım 2): spektrogram ayarları
N_FFT = 400        # 25 ms'lik pencere
HOP = 160          # 10 ms'lik adım
N_MELS = 80        # 80 frekans bandı


def _load_audio(file_bytes: bytes) -> np.ndarray:
    """Yüklenen dosyayı 16 kHz, mono, -1 ile 1 arası sayı dizisine çevirir."""
    audio, _ = librosa.load(io.BytesIO(file_bytes), sr=TARGET_SR, mono=True)
    return audio.astype(np.float32)


# YENİ (Adım 2)
def _spectrogram_figure(audio: np.ndarray):
    """Raporda ve arayüzde gösterilecek mel spektrogram grafiğini çizer."""
    mel = librosa.feature.melspectrogram(
        y=audio, sr=TARGET_SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    img = librosa.display.specshow(
        mel_db, sr=TARGET_SR, hop_length=HOP, x_axis="time", y_axis="mel",
        ax=ax, vmin=-80, vmax=0)
    fig.colorbar(img, ax=ax, format="%+2.0f dB", label="Güç")
    ax.set_title("Mel Spektrogram")
    ax.set_xlabel("Zaman (saniye)")
    ax.set_ylabel("Frekans (Hz)")
    fig.tight_layout()
    return fig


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

        # YENİ (Adım 2): 4) Görseller
        figures = {"Mel Spektrogram": _spectrogram_figure(audio)}

        # TODO Adım 3: modelle sahte olma olasılığını hesapla
        return AnalysisResult(
            method=METHOD_NAME,
            score=0.5,
            verdict=Verdict.INCONCLUSIVE,
            findings=[f"Ses yüklendi: {duration:.2f} sn, {TARGET_SR} Hz, mono.",
                      "Yapay zekâ modeli henüz eklenmedi."],
            figures=figures,                                  # YENİ (Adım 2)
            details={"sampling_rate": TARGET_SR,
                     "duration_sec": round(duration, 2),
                     "num_samples": len(audio)},
            media_type="audio",
            elapsed_sec=round(time.time() - t0, 2),
        )

    except Exception as e:
        return AnalysisResult.error(METHOD_NAME, str(e), media_type="audio")