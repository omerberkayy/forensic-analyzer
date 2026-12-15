# modules/audio_model.py
# Paket 4 - Ses Analizi: sesin gerçek mi yoksa yapay zekâ ile mi üretildiğini tahmin eder.
import io
import time
from functools import lru_cache                    # YENİ (Adım 3)

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")                              # pencere açmadan çiz
import matplotlib.pyplot as plt
import numpy as np
import torch                                       # YENİ (Adım 3)
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification  # YENİ (Adım 3)

from core.common import AnalysisResult, verdict_from_score  # YENİ (Adım 3): Verdict yerine

METHOD_NAME = "Audio AI"
TARGET_SR = 16000                                  # model 16 kHz ses bekliyor
MIN_SEC = 1.0                                      # bundan kısa ses analiz edilmez
SUPPORTED_EXT = (".wav", ".mp3", ".flac", ".ogg")  # kabul edilen dosya türleri

# Spektrogram ayarları
N_FFT = 400        # 25 ms'lik pencere
HOP = 160          # 10 ms'lik adım
N_MELS = 80        # 80 frekans bandı

# YENİ (Adım 3): Model ayarları
# Model seçimi: In-the-Wild'dan 20 sesle yapılan karşılaştırmada en iyi sonucu verdi
# (Bisher ASVspoof modeli 0/10, MelodyMachine 6/10, Heem2 8/10 sahte yakaladı).
MODEL_ID = "Heem2/Deepfake-audio-detection"
FAKE_LABELS = {"fake", "spoof", "aivoice"}         # modelden modele "sahte" etiketinin adı değişiyor


def _load_audio(file_bytes: bytes) -> np.ndarray:
    """Yüklenen dosyayı 16 kHz, mono, -1 ile 1 arası sayı dizisine çevirir."""
    audio, _ = librosa.load(io.BytesIO(file_bytes), sr=TARGET_SR, mono=True)
    return audio.astype(np.float32)


# YENİ (Adım 3)
@lru_cache(maxsize=1)
def _load_model():
    """Modeli bir kez yükler, sonraki çağrılarda bellekteki kopyayı kullanır."""
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
    model.eval()

    # "Sahte" etiketinin hangi sırada olduğunu bul (Heem2'de 0: 'AIVoice')
    fake_idx = None
    for idx, label in model.config.id2label.items():
        if label.lower() in FAKE_LABELS:
            fake_idx = int(idx)
    if fake_idx is None:
        raise RuntimeError(f"Modelde 'sahte' etiketi bulunamadı: {model.config.id2label}")

    return extractor, model, fake_idx


# YENİ (Adım 3)
def _predict(audio: np.ndarray) -> float:
    """Sesin yapay zekâ ile üretilmiş olma olasılığını (0-1) döndürür."""
    extractor, model, fake_idx = _load_model()
    inputs = extractor(audio, sampling_rate=TARGET_SR, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=-1)[0, fake_idx].item()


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

        # YENİ (Adım 3): 4) Model tahmini
        score = _predict(audio)
        verdict = verdict_from_score(score)   # <0,35 gerçek, <0,65 şüpheli, üstü sahte

        # 5) Görseller
        figures = {"Mel Spektrogram": _spectrogram_figure(audio)}

        # YENİ (Adım 3): 6) Bulgular
        findings = [
            f"Yapay zekâ üretimi olasılığı: %{score * 100:.1f}",
            f"Analiz edilen ses: {duration:.2f} sn, {TARGET_SR} Hz, mono.",
            "Not: Bu bir olasılık değerlendirmesidir. Model, eğitimde görmediği "
            "ses üretim yöntemlerinde ve temiz stüdyo kayıtlarında yanılabilir.",
        ]

        return AnalysisResult(
            method=METHOD_NAME,
            score=score,                                   # YENİ (Adım 3)
            verdict=verdict,                               # YENİ (Adım 3)
            findings=findings,
            figures=figures,
            details={"model": MODEL_ID,                    # YENİ (Adım 3)
                     "fake_prob": round(score, 4),         # YENİ (Adım 3)
                     "sampling_rate": TARGET_SR,
                     "duration_sec": round(duration, 2),
                     "num_samples": len(audio)},
            media_type="audio",
            elapsed_sec=round(time.time() - t0, 2),
        )

    except Exception as e:
        return AnalysisResult.error(METHOD_NAME, str(e), media_type="audio")