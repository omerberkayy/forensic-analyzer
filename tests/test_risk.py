import pytest

from core.common import AnalysisResult, Verdict, verdict_from_score
from core import risk
from core.risk import WEIGHTS, compute_overall, top_findings


def res(method, score, verdict=None, media="image", findings=None, details=None):
    return AnalysisResult(method=method, score=score,
                          verdict=verdict or verdict_from_score(score),
                          findings=findings or [], details=details or {}, media_type=media)


def three(ela=0.2, exif=0.2, ai=0.2):
    return {"ELA": res("ELA", ela), "EXIF": res("EXIF", exif), "Image AI": res("Image AI", ai)}


@pytest.mark.parametrize("media", ["image", "audio"])
def test_weights_sum_to_one(media):
    assert sum(WEIGHTS[media].values()) == pytest.approx(1.0)


def test_weighted_average():
    out = compute_overall(three(ela=0.2, exif=0.4, ai=0.6), "image")
    expected = 0.2 * 0.30 + 0.4 * 0.25 + 0.6 * 0.45
    assert out["score"] == pytest.approx(expected)
    assert out["coverage"] == 1.0 and out["notes"] == []


def test_all_low_is_authentic_low_level():
    out = compute_overall(three(0.05, 0.1, 0.1), "image")
    assert out["verdict"] == Verdict.AUTHENTIC and out["level"] == "Düşük"


def test_all_high_is_manipulated_high_level():
    out = compute_overall(three(0.9, 0.8, 0.95), "image")
    assert out["verdict"] == Verdict.MANIPULATED and out["level"] == "Yüksek"


@pytest.mark.parametrize("bad", [Verdict.ERROR, Verdict.INCONCLUSIVE])
def test_error_and_inconclusive_are_excluded_and_weights_renormalized(bad):
    r = three(ela=0.8, ai=0.6)
    r["EXIF"] = res("EXIF", 0.0, verdict=bad)
    out = compute_overall(r, "image")
    assert "EXIF" in out["excluded"] and "EXIF" not in out["used"]
    w = out["contributions"]
    assert sum(c["weight"] for c in w.values()) == pytest.approx(1.0)
    assert out["score"] == pytest.approx((0.8 * 0.30 + 0.6 * 0.45) / 0.75)
    assert any("2/3" in n for n in out["notes"])


def test_no_valid_results_means_not_enough_data():
    out = compute_overall({"ELA": res("ELA", 0.0, verdict=Verdict.ERROR)}, "image")
    assert out["score"] is None and out["level"] == "Yeterli veri yok"
    assert out["verdict"] == Verdict.INCONCLUSIVE


def test_empty_results():
    out = compute_overall({}, "image")
    assert out["score"] is None and out["used"] == []
    assert set(out["missing"]) == set(WEIGHTS["image"])


def test_strong_signal_floor():
    out = compute_overall(three(ela=0.95, exif=0.0, ai=0.0), "image")
    assert out["raw_score"] < 0.5
    assert out["score"] == pytest.approx(risk.STRONG_SIGNAL_FLOOR)
    assert out["floor_applied"] and out["verdict"] == Verdict.SUSPICIOUS


def test_strong_signal_floor_not_applied_when_already_high():
    out = compute_overall(three(0.95, 0.95, 0.95), "image")
    assert not out["floor_applied"]


def test_no_floor_below_strong_threshold():
    out = compute_overall(three(ela=0.85, exif=0.0, ai=0.0), "image")
    assert not out["floor_applied"] and out["score"] == pytest.approx(out["raw_score"])


def test_agreement_high_when_scores_equal_low_when_split():
    same = compute_overall(three(0.5, 0.5, 0.5), "image")
    split = compute_overall(three(0.0, 1.0, 0.0), "image")
    assert same["agreement"] == pytest.approx(1.0)
    assert split["agreement"] < 0.5
    assert "çelişiyor" in split["agreement_label"]


def test_agreement_none_for_single_module():
    out = compute_overall({"Audio AI": res("Audio AI", 0.9, media="audio")}, "audio")
    assert out["agreement"] is None
    assert out["score"] == pytest.approx(0.9)


def test_audio_media():
    out = compute_overall({"Audio AI": res("Audio AI", 0.1, media="audio")}, "audio")
    assert out["verdict"] == Verdict.AUTHENTIC


def test_unknown_module_is_ignored_with_reason():
    r = three()
    r["Yeni"] = res("Yeni", 1.0)
    out = compute_overall(r, "image")
    assert "Yeni" in out["excluded"] and "Yeni" not in out["used"]


def test_stub_modules_are_flagged():
    r = three()
    r["ELA"] = res("ELA", 0.5, details={"stub": True})
    out = compute_overall(r, "image")
    assert out["stub_modules"] == ["ELA"]
    assert any("stub" in n for n in out["notes"])


def test_media_type_is_inferred_from_results():
    out = compute_overall({"Audio AI": res("Audio AI", 0.2, media="audio")})
    assert out["media_type"] == "audio"


@pytest.mark.parametrize("score,level", [(0.0, "Düşük"), (0.349, "Düşük"), (0.35, "Orta"),
                                         (0.649, "Orta"), (0.65, "Yüksek"), (1.0, "Yüksek")])
def test_level_thresholds(score, level):
    assert risk.level_from_score(score) == level


def test_score_always_in_range():
    for a in (0.0, 0.5, 1.0):
        out = compute_overall(three(a, a, a), "image")
        assert 0.0 <= out["score"] <= 1.0


def test_top_findings_orders_by_score_and_skips_errors():
    r = {
        "ELA": res("ELA", 0.9, findings=["ELA bulgu 1", "ELA bulgu 2", "ELA bulgu 3"]),
        "EXIF": res("EXIF", 0.1, findings=["EXIF bulgu"]),
        "Image AI": res("Image AI", 0.0, verdict=Verdict.ERROR, findings=["Analiz başarısız"]),
    }
    out = top_findings(r, per_module=2)
    assert out[0] == ("ELA", "ELA bulgu 1")
    assert ("ELA", "ELA bulgu 3") not in out
    assert all(m != "Image AI" for m, _ in out)
