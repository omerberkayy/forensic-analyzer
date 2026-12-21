# core/risk.py
"""
Genel risk skoru: modül sonuçlarını tek bir skorda birleştirir.

Kurallar
  1. Ağırlıklı ortalama. ERROR ve INCONCLUSIVE sonuçlar hesaba katılmaz,
     kalan modüllerin ağırlıkları yeniden normalize edilir.
  2. Güçlü sinyal kuralı: herhangi bir modül >= STRONG_SIGNAL ise genel skor
     en az STRONG_SIGNAL_FLOOR olur (tek güçlü bulgu ortalamada kaybolmasın).
  3. Uyum göstergesi: modül skorlarının standart sapmasından türetilir.
  4. Hiç geçerli sonuç yoksa "Yeterli veri yok" döner.

Bu dosya streamlit'e bağımlı değildir, tek başına test edilebilir.
"""
from statistics import pstdev
from typing import Dict, List, Optional, Tuple

from core.common import AnalysisResult, Verdict, verdict_from_score

# Ağırlıklar (her medya türünde toplamı 1.0). Anahtarlar AnalysisResult.method ile aynı olmalı.
# Image AI modeli yapay üretim yüzlerine odaklı olduğundan montaj tespitinde ELA ve EXIF
# de anlamlı pay alır; değerleri test sonuçlarına göre burada ayarlayabilirsin.
WEIGHTS: Dict[str, Dict[str, float]] = {
    "image": {"ELA": 0.30, "EXIF": 0.25, "Image AI": 0.45},
    "audio": {"Audio AI": 1.0},
}

STRONG_SIGNAL = 0.90
STRONG_SIGNAL_FLOOR = 0.50

LOW_MAX = 0.35
HIGH_MIN = 0.65

NOT_USED = (Verdict.ERROR, Verdict.INCONCLUSIVE)


def level_from_score(score: float) -> str:
    if score < LOW_MAX:
        return "Düşük"
    if score < HIGH_MIN:
        return "Orta"
    return "Yüksek"


def agreement_label(agreement: Optional[float]) -> str:
    if agreement is None:
        return "Hesaplanamadı (tek yöntem)"
    if agreement >= 0.80:
        return "Yüksek uyum"
    if agreement >= 0.50:
        return "Orta uyum"
    return "Düşük uyum (yöntemler çelişiyor)"


def _empty(media_type, notes, excluded, missing) -> dict:
    return {
        "score": None, "raw_score": None, "verdict": Verdict.INCONCLUSIVE,
        "level": "Yeterli veri yok", "contributions": {}, "agreement": None,
        "agreement_label": agreement_label(None), "used": [], "excluded": excluded,
        "missing": missing, "coverage": 0.0, "floor_applied": False,
        "stub_modules": [], "notes": notes, "media_type": media_type,
    }


def compute_overall(results: Dict[str, AnalysisResult],
                    media_type: Optional[str] = None) -> dict:
    """results: {"ELA": AnalysisResult, ...}  ->  genel risk sözlüğü."""
    results = results or {}
    if media_type is None:
        first = next(iter(results.values()), None)
        media_type = first.media_type if first else "image"
    weights = WEIGHTS.get(media_type, {})

    notes: List[str] = []
    excluded: Dict[str, str] = {}
    used: Dict[str, AnalysisResult] = {}

    for name, res in results.items():
        if name not in weights:
            excluded[name] = "Bu medya türü için ağırlığı tanımlı değil"
        elif res.verdict == Verdict.ERROR:
            excluded[name] = "Analiz hatası"
        elif res.verdict == Verdict.INCONCLUSIVE:
            excluded[name] = "Sonuç çıkarılamadı"
        else:
            used[name] = res

    missing = [n for n in weights if n not in results]

    if not used:
        notes.append("Hesaplamaya katılabilecek geçerli bir analiz sonucu yok.")
        return _empty(media_type, notes, excluded, missing)

    total_w = sum(weights[n] for n in used)
    contributions = {}
    raw = 0.0
    for name, res in used.items():
        w = weights[name] / total_w
        contributions[name] = {"score": res.score, "weight": w,
                               "contribution": res.score * w}
        raw += res.score * w

    score = raw
    floor_applied = False
    strongest_name, strongest = max(used.items(), key=lambda kv: kv[1].score)
    if strongest.score >= STRONG_SIGNAL and score < STRONG_SIGNAL_FLOOR:
        score = STRONG_SIGNAL_FLOOR
        floor_applied = True
        notes.append(
            f"{strongest_name} çok yüksek skor verdi (%{strongest.score * 100:.0f}); "
            "tek güçlü bulgu ortalamada kaybolmasın diye genel skor en az "
            f"%{STRONG_SIGNAL_FLOOR * 100:.0f} yapıldı.")

    scores = [r.score for r in used.values()]
    agreement = None
    if len(scores) >= 2:
        agreement = max(0.0, 1.0 - 2.0 * pstdev(scores))   # skorlar 0-1'de en çok 0.5 sapar

    stub_modules = [n for n, r in used.items() if r.details.get("stub")]
    if stub_modules:
        notes.append("Sahte (stub) skor kullanan modül var: "
                     + ", ".join(stub_modules) + ". Gerçek analiz henüz eklenmemiş.")

    if len(used) < len(weights):
        eksik = [n for n in weights if n not in used]
        notes.append(f"Skor {len(used)}/{len(weights)} yöntemle hesaplandı. "
                     f"Katılmayan: {', '.join(eksik)}.")

    return {
        "score": score, "raw_score": raw, "verdict": verdict_from_score(score),
        "level": level_from_score(score), "contributions": contributions,
        "agreement": agreement, "agreement_label": agreement_label(agreement),
        "used": list(used), "excluded": excluded, "missing": missing,
        "coverage": len(used) / len(weights), "floor_applied": floor_applied,
        "stub_modules": stub_modules, "notes": notes, "media_type": media_type,
    }


def top_findings(results: Dict[str, AnalysisResult], per_module: int = 2,
                 limit: int = 6) -> List[Tuple[str, str]]:
    """En yüksek skorlu modüllerden başlayarak (yöntem, bulgu) listesi."""
    valid = [(n, r) for n, r in (results or {}).items() if r.verdict not in NOT_USED]
    valid.sort(key=lambda kv: kv[1].score, reverse=True)
    out = []
    for name, res in valid:
        for text in res.findings[:per_module]:
            out.append((name, text))
    return out[:limit]
