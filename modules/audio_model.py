# modules/audio_model.py
# Paket 4 - Ses Analizi: sesin gerçek mi yoksa yapay zekâ ile mi üretildiğini tahmin eder.
"""
Kullanılan model: Hugging Face üzerindeki wav2vec2 tabanlı, ASVspoof verisiyle
ince ayar yapılmış bir sınıflandırıcı. Uzun kayıtlar SEGMENT_SEC uzunluğunda
parçalara bölünür, her parça ayrı ayrı değerlendirilir ve sonuçlar birleştirilir.

score: 0 = gerçek insan sesi, 1 = yapay zekâ üretimi (common.py ile aynı yön).
"""
import io
import time
from functools import lru_cache

import numpy as np

from core.common import AnalysisResult, verdict_from_score

METHOD_NAME = "Audio AI"
MODEL_ID = "Bisher/wav2vec2_ASV_deepfake_audio_detection"

TARGET_SR = 16000        # wav2vec2 modelleri 16 kHz ses bekler
SEGMENT_SEC = 4.0        # her parçanın uzunluğu (saniye)
MIN_SEC = 1.0            # bundan kısa ses analiz edilmez
MAX_SEC = 120.0          # daha uzun kayıtların yalnızca ilk kısmı analiz edilir
SILENCE_RMS = 0.005      # bu enerjinin altındaki parçalar "sessiz" sayılıp atlanır

# Modelden modele etiket isimleri değişiyor; "sahte" anlamına gelenler:
FAKE_LABELS = {"fake", "spoof", "aivoice", "ai", "synthetic", "deepfake"}

SUPPORTED_EXT = (".wav", ".mp3", ".flac", ".ogg")


# ----------------------------------------------------------------------
# Model yükleme (bir kez yüklenir, sonra bellekte kalır)
# ----------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load_model():
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
    model.eval()

    fake_idx = None
    for idx, label in model.config.id2label.items():
        if str(label).lower() in FAKE_LABELS:
            fake_idx = int(idx)
            break
    if fake_idx is None:
        raise RuntimeError(f"Modelin 'sahte' etiketi bulunamadı: {model.config.id2label}")

    torch.set_grad_enabled(False)
    return extractor, model, fake_idx


# ----------------------------------------------------------------------
# Ses ön işleme
# ----------------------------------------------------------------------
def _load_audio(file_bytes: bytes) -> np.ndarray:
    """Byte dizisini 16 kHz, mono, float32 sinyale çevirir."""
    import librosa

    audio, _ = librosa.load(io.BytesIO(file_bytes), sr=TARGET_SR, mono=True)
    return audio.astype(np.float32)


def _split_segments(audio: np.ndarray):
    """Sesi SEGMENT_SEC uzunluğunda parçalara böler, sessiz parçaları atlar.
    Dönen liste: [(başlangıç_saniyesi, parça), ...]"""
    seg_len = int(SEGMENT_SEC * TARGET_SR)
    min_len = int(MIN_SEC * TARGET_SR)
    segments = []
    for start in range(0, len(audio), seg_len):
        seg = audio[start:start + seg_len]
        if len(seg) < min_len:          # sondaki çok kısa artık
            continue
        if np.sqrt(np.mean(seg ** 2)) < SILENCE_RMS:
            continue
        segments.append((start / TARGET_SR, seg))
    return segments


def _predict_segments(segments):
    """Her parça için 'sahte' olasılığını döndürür."""
    import torch

    extractor, model, fake_idx = _load_model()
    probs = []
    with torch.no_grad():
        for _, seg in segments:
            inputs = extractor(seg, sampling_rate=TARGET_SR, return_tensors="pt")
            logits = model(**inputs).logits
            p = torch.softmax(logits, dim=-1)[0, fake_idx].item()
            probs.append(p)
    return probs


# ----------------------------------------------------------------------
# Görseller
# ----------------------------------------------------------------------
def _spectrogram_figure(audio: np.ndarray):
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.5))
    mel = librosa.feature.melspectrogram(y=audio, sr=TARGET_SR, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(mel_db, sr=TARGET_SR, x_axis="time",
                                   y_axis="mel", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Mel Spektrogram")
    fig.tight_layout()
    return fig


def _segment_figure(segments, probs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    starts = [s for s, _ in segments]
    colors = ["#c0392b" if p >= 0.65 else "#e67e22" if p >= 0.35 else "#27ae60"
              for p in probs]
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(starts, probs, width=SEGMENT_SEC * 0.9, align="edge", color=colors)
    ax.axhline(0.65, color="#c0392b", ls="--", lw=1, label="Sahte eşiği (0.65)")
    ax.axhline(0.35, color="#e67e22", ls="--", lw=1, label="Şüpheli eşiği (0.35)")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Zaman (saniye)")
    ax.set_ylabel("AI üretimi olasılığı")
    ax.set_title("Parça Bazında Yapay Zekâ Olasılığı")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Ana fonksiyon
# ----------------------------------------------------------------------
def analyze(file_bytes: bytes, filename: str) -> AnalysisResult:
    t0 = time.time()
    try:
        if not filename.lower().endswith(SUPPORTED_EXT):
            return AnalysisResult.error(
                METHOD_NAME,
                f"Desteklenmeyen dosya türü. Desteklenenler: {', '.join(SUPPORTED_EXT)}",
                media_type="audio")

        audio = _load_audio(file_bytes)
        duration = len(audio) / TARGET_SR
        if duration < MIN_SEC:
            return AnalysisResult.error(
                METHOD_NAME, f"Ses çok kısa ({duration:.1f} sn), en az {MIN_SEC:.0f} sn gerekli.",
                media_type="audio")

        findings = []
        truncated = duration > MAX_SEC
        analysed = audio[:int(MAX_SEC * TARGET_SR)] if truncated else audio
        if truncated:
            findings.append(f"Kayıt {duration:.0f} sn; yalnızca ilk {MAX_SEC:.0f} sn analiz edildi.")

        segments = _split_segments(analysed)
        if not segments:
            return AnalysisResult.error(
                METHOD_NAME, "Kayıtta analiz edilebilecek konuşma bulunamadı (sessiz).",
                media_type="audio")

        probs = _predict_segments(segments)
        score = float(np.mean(probs))
        verdict = verdict_from_score(score)

        n_fake = sum(p >= 0.65 for p in probs)
        n_susp = sum(0.35 <= p < 0.65 for p in probs)
        findings.insert(0, f"Ortalama yapay zekâ üretimi olasılığı: %{score * 100:.1f}")
        findings.append(f"{len(probs)} parçanın {n_fake} tanesi 'sahte', "
                        f"{n_susp} tanesi 'şüpheli' bölgede.")
        if len(probs) > 1 and n_fake and n_fake < len(probs):
            fake_times = [f"{s:.0f}-{s + SEGMENT_SEC:.0f} sn"
                          for (s, _), p in zip(segments, probs) if p >= 0.65]
            findings.append("Yapay zekâ izine rastlanan bölümler: " + ", ".join(fake_times)
                            + " (kayıtta kısmi müdahale olabilir).")
        if score < 0.35:
            findings.append("Model kayıtta belirgin bir sentetik ses izi tespit etmedi.")
        findings.append("Not: Bu bir olasılık değerlendirmesidir. Model, eğitimde "
                        "görmediği ses üretim sistemlerinde yanılabilir.")

        figures = {
            "Mel Spektrogram": _spectrogram_figure(analysed),
            "Parça Bazında Olasılık": _segment_figure(segments, probs),
        }
        details = {
            "model": MODEL_ID,
            "sampling_rate": TARGET_SR,
            "duration_sec": round(duration, 2),
            "segment_sec": SEGMENT_SEC,
            "segment_count": len(probs),
            "segment_scores": [{"start_sec": round(s, 2), "fake_prob": round(p, 4)}
                               for (s, _), p in zip(segments, probs)],
            "max_segment_score": round(max(probs), 4),
            "min_segment_score": round(min(probs), 4),
        }
        return AnalysisResult(
            method=METHOD_NAME, score=score, verdict=verdict,
            findings=findings, figures=figures, details=details,
            media_type="audio", elapsed_sec=round(time.time() - t0, 2))

    except Exception as e:
        return AnalysisResult.error(METHOD_NAME, str(e), media_type="audio")