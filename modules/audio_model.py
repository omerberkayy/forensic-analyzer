# modules/audio_model.py
# Paket 4 - Ses Analizi: sesin gerçek mi yoksa yapay zekâ ile mi üretildiğini tahmin eder.
import io
import time
from functools import lru_cache

import av                                          # YENİ (Adım 5): m4a gibi formatlar için
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")                              # pencere açmadan çiz
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from core.common import AnalysisResult, verdict_from_score

METHOD_NAME = "Audio AI"
TARGET_SR = 16000                                  # model 16 kHz ses bekliyor
MIN_SEC = 1.0                                      # bundan kısa ses/parça analiz edilmez
SUPPORTED_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a")  # kabul edilen dosya türleri

# Spektrogram ayarları
N_FFT = 400        # 25 ms'lik pencere
HOP = 160          # 10 ms'lik adım
N_MELS = 80        # 80 frekans bandı

# Model ayarları
# Model seçimi: In-the-Wild'dan 20 sesle yapılan karşılaştırmada en iyi sonucu verdi
# (Bisher ASVspoof modeli 0/10, MelodyMachine 6/10, Heem2 8/10 sahte yakaladı).
MODEL_ID = "Heem2/Deepfake-audio-detection"
FAKE_LABELS = {"fake", "spoof", "aivoice"}         # modelden modele "sahte" etiketinin adı değişiyor

# YENİ (Adım 4): Parça ayarları
SEGMENT_SEC = 4.0          # her parçanın uzunluğu (Müller vd. 2022'de de 4 sn kullanılıyor)
SILENCE_RMS = 0.005        # bu enerjinin altındaki parçalar sessiz sayılıp atlanır
FAKE_TH, SUSP_TH = 0.65, 0.35   # common.py'deki verdict_from_score eşikleriyle aynı


def _load_audio(file_bytes: bytes) -> np.ndarray:
    """Yüklenen dosyayı 16 kHz, mono, -1 ile 1 arası sayı dizisine çevirir.
    wav, mp3, flac, ogg: librosa okur. m4a (telefon kayıtları): PyAV okur."""
    try:
        audio, _ = librosa.load(io.BytesIO(file_bytes), sr=TARGET_SR, mono=True)
    except Exception:
        audio = _decode_with_av(file_bytes)        # YENİ (Adım 5)
    return audio.astype(np.float32)


# YENİ (Adım 5)
def _decode_with_av(file_bytes: bytes) -> np.ndarray:
    """librosa'nın okuyamadığı formatları (ör. m4a/AAC) FFmpeg tabanlı PyAV ile çözer."""
    parcalar = []
    with av.open(io.BytesIO(file_bytes)) as kap:
        # Her ses karesini 16 kHz, tek kanal, ondalıklı sayıya dönüştür
        donusturucu = av.AudioResampler(format="flt", layout="mono", rate=TARGET_SR)
        for kare in kap.decode(audio=0):
            for k in donusturucu.resample(kare):
                parcalar.append(k.to_ndarray().reshape(-1))
        for k in donusturucu.resample(None):       # dönüştürücüde kalan son örnekler
            parcalar.append(k.to_ndarray().reshape(-1))
    if not parcalar:
        raise ValueError("Dosyada çözülebilen bir ses bulunamadı.")
    return np.concatenate(parcalar)

@lru_cache(maxsize=1)
def _load_model():
    """Modeli bir kez yükler, sonraki çağrılarda bellekteki kopyayı kullanır."""
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
    model.eval()

    fake_idx = None
    for idx, label in model.config.id2label.items():
        if label.lower() in FAKE_LABELS:
            fake_idx = int(idx)
    if fake_idx is None:
        raise RuntimeError(f"Modelde 'sahte' etiketi bulunamadı: {model.config.id2label}")

    return extractor, model, fake_idx


def _predict(audio: np.ndarray) -> float:
    """Bir ses parçasının yapay zekâ ile üretilmiş olma olasılığını (0-1) döndürür."""
    extractor, model, fake_idx = _load_model()
    inputs = extractor(audio, sampling_rate=TARGET_SR, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=-1)[0, fake_idx].item()


# YENİ (Adım 4)
def _split_segments(audio: np.ndarray):
    """Sesi SEGMENT_SEC uzunluğunda parçalara böler.
    Döndürür: (parçalar, atlanan_sessiz_sayısı); parçalar = [(başlangıç_sn, bitiş_sn, ses), ...]"""
    seg_len = int(SEGMENT_SEC * TARGET_SR)
    min_len = int(MIN_SEC * TARGET_SR)
    segments, skipped_silent = [], 0
    for start in range(0, len(audio), seg_len):
        seg = audio[start:start + seg_len]
        if len(seg) < min_len:                       # sondaki çok kısa artık
            continue
        if np.sqrt(np.mean(seg ** 2)) < SILENCE_RMS:  # neredeyse sessiz
            skipped_silent += 1
            continue
        segments.append((start / TARGET_SR, (start + len(seg)) / TARGET_SR, seg))
    return segments, skipped_silent


# YENİ (Adım 4)
def _merge_ranges(ranges):
    """Art arda gelen zaman aralıklarını birleştirir: [(8,12),(12,16)] -> [(8,16)]"""
    merged = []
    for a, b in ranges:
        if merged and abs(merged[-1][1] - a) < 1e-6:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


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


# YENİ (Adım 4)
def _segment_figure(segments, probs):
    """Her parçanın AI olasılığını zaman ekseninde çubuk grafik olarak çizer."""
    starts = [a for a, _, _ in segments]
    widths = [(b - a) * 0.9 for a, b, _ in segments]
    colors = ["#c0392b" if p >= FAKE_TH else "#e67e22" if p >= SUSP_TH else "#2e86de"
              for p in probs]

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(starts, probs, width=widths, align="edge", color=colors)
    ax.axhline(FAKE_TH, color="#c0392b", ls="--", lw=1, label=f"Sahte eşiği ({FAKE_TH})")
    ax.axhline(SUSP_TH, color="#e67e22", ls="--", lw=1, label=f"Şüpheli eşiği ({SUSP_TH})")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Zaman (saniye)")
    ax.set_ylabel("AI üretimi olasılığı")
    ax.set_title(f"Parça Bazında Yapay Zekâ Olasılığı ({SEGMENT_SEC:.0f} sn'lik parçalar)")
    ax.legend(loc="upper right", fontsize=8)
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

        # YENİ (Adım 4): 4) Parçalara böl
        segments, skipped_silent = _split_segments(audio)
        if not segments:
            return AnalysisResult.error(
                METHOD_NAME, "Kayıtta analiz edilebilecek konuşma bulunamadı (sessiz).",
                media_type="audio")

        # YENİ (Adım 4): 5) Her parçayı modele sor
        probs = [_predict(seg) for _, _, seg in segments]

        # YENİ (Adım 4): 6) Genel skor = en yüksek parça skoru
        # (Bir kaydın bir bölümü bile sahteyse kayıt güvenilir bir delil değildir;
        #  ortalama, kısa sahte bölümleri gerçek kısımlarla "sulandırır".)
        score = float(max(probs))
        verdict = verdict_from_score(score)

        # 7) Görseller
        figures = {"Mel Spektrogram": _spectrogram_figure(audio),
                   "Parça Bazında Olasılık": _segment_figure(segments, probs)}   # YENİ (Adım 4)

        # YENİ (Adım 4): 8) Bulgular
        n = len(probs)
        fake_ranges = [(a, b) for (a, b, _), p in zip(segments, probs) if p >= FAKE_TH]
        n_fake = len(fake_ranges)
        n_susp = sum(SUSP_TH <= p < FAKE_TH for p in probs)

        findings = [
            f"Yapay zekâ üretimi olasılığı (en yüksek parça): %{score * 100:.1f}",
            f"Kayıt {duration:.1f} sn; {SEGMENT_SEC:.0f} sn'lik {n + skipped_silent} parçaya "
            f"bölündü, {n} parça analiz edildi. "
            f"{n_fake} parça 'sahte', {n_susp} parça 'şüpheli' bölgede.",
        ]
        if fake_ranges:
            araliklar = ", ".join(f"{a:.0f}-{b:.0f} sn" for a, b in _merge_ranges(fake_ranges))
            findings.append(f"Yapay zekâ izine rastlanan bölümler: {araliklar}.")
        if 0 < n_fake < n:
            findings.append("İz kaydın yalnızca bir bölümünde bulundu: gerçek bir kayda "
                            "sonradan eklenmiş sahte bölüm olabilir.")
        if n_fake == 1 and n > 1:
            findings.append("Uyarı: İz yalnızca tek bir parçada; tek parçalık sonuçlar "
                            "yanlış alarm olabilir, o bölümün ayrıca incelenmesi önerilir.")
        if skipped_silent:
            findings.append(f"{skipped_silent} sessiz parça analiz dışı bırakıldı.")
        findings.append(f"Not: Bu bir olasılık değerlendirmesidir. Yaklaşık {SEGMENT_SEC:.0f} "
                        "saniyeden kısa müdahaleler gözden kaçabilir; model eğitimde görmediği "
                        "ses üretim yöntemlerinde ve temiz stüdyo kayıtlarında yanılabilir.")

        return AnalysisResult(
            method=METHOD_NAME,
            score=score,
            verdict=verdict,
            findings=findings,
            figures=figures,
            details={"model": MODEL_ID,
                     "sampling_rate": TARGET_SR,
                     "duration_sec": round(duration, 2),
                     "segment_sec": SEGMENT_SEC,                              # YENİ (Adım 4)
                     "segment_count": n,                                      # YENİ (Adım 4)
                     "skipped_silent": skipped_silent,                        # YENİ (Adım 4)
                     "segment_scores": [{"start_sec": round(a, 2),            # YENİ (Adım 4)
                                         "end_sec": round(b, 2),
                                         "fake_prob": round(p, 4)}
                                        for (a, b, _), p in zip(segments, probs)],
                     "max_segment_score": round(max(probs), 4),               # YENİ (Adım 4)
                     "mean_segment_score": round(float(np.mean(probs)), 4)},  # YENİ (Adım 4)
            media_type="audio",
            elapsed_sec=round(time.time() - t0, 2),
        )

    except Exception as e:
        return AnalysisResult.error(METHOD_NAME, str(e), media_type="audio")
