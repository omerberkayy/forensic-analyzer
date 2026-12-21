import pytest

from core.common import AnalysisResult, Verdict, verdict_from_score


@pytest.mark.parametrize("score,expected", [
    (0.0, Verdict.AUTHENTIC), (0.349, Verdict.AUTHENTIC),
    (0.35, Verdict.SUSPICIOUS), (0.649, Verdict.SUSPICIOUS),
    (0.65, Verdict.MANIPULATED), (1.0, Verdict.MANIPULATED)])
def test_verdict_thresholds(score, expected):
    assert verdict_from_score(score) == expected


def test_custom_thresholds():
    assert verdict_from_score(0.7, low=0.4, high=0.8) == Verdict.SUSPICIOUS


@pytest.mark.parametrize("raw,clamped", [(1.3, 1.0), (-0.2, 0.0), (0.5, 0.5)])
def test_score_is_clamped(raw, clamped):
    r = AnalysisResult(method="X", score=raw, verdict=Verdict.AUTHENTIC)
    assert r.score == clamped


def test_error_result():
    r = AnalysisResult.error("ELA", "bozuk dosya")
    assert r.verdict == Verdict.ERROR and r.score == 0.0
    assert "bozuk dosya" in r.findings[0]


def test_default_lists_are_not_shared():
    a = AnalysisResult(method="A", score=0.1, verdict=Verdict.AUTHENTIC)
    b = AnalysisResult(method="B", score=0.1, verdict=Verdict.AUTHENTIC)
    a.findings.append("x")
    assert b.findings == []
