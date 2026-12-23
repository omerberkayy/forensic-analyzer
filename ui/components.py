import time
import streamlit as st
from core.common import AnalysisResult, Verdict

VERDICT_UI = {
    Verdict.AUTHENTIC:    ("🟢", "Gerçek görünüyor", "success"),
    Verdict.SUSPICIOUS:   ("🟡", "Şüpheli",          "warning"),
    Verdict.MANIPULATED:  ("🔴", "Manipüle / AI üretimi", "error"),
    Verdict.INCONCLUSIVE: ("⚪", "Sonuç çıkarılamadı", "info"),
    Verdict.ERROR:        ("⚠️", "Analiz hatası",     "error"),
}


def run_module(name: str, fn, file_bytes: bytes, filename: str) -> AnalysisResult:
    """Modülü güvenli çalıştırır, süreyi ölçer, sonucu session_state'e yazar."""
    t0 = time.time()
    try:
        res = fn(file_bytes, filename)
    except Exception as e:  # modül kuralı ihlal etse bile uygulama çökmesin
        res = AnalysisResult.error(name, str(e))
    res.elapsed_sec = round(time.time() - t0, 2)
    st.session_state.results[name] = res
    st.session_state.pop("report_cache", None)   # sonuç değişti, eski rapor geçersiz
    return res


def run_all(modules: dict, file_bytes: bytes, filename: str):
    """modules: {"ELA": ela.analyze, ...}"""
    bar = st.progress(0.0, text="Analiz başlıyor...")
    for i, (name, fn) in enumerate(modules.items()):
        bar.progress(i / len(modules), text=f"{name} çalışıyor...")
        run_module(name, fn, file_bytes, filename)
    bar.progress(1.0, text="Analiz tamamlandı ✅")


def _show_figure(title, fig):
    st.caption(title)
    # matplotlib Figure mı, PIL/numpy mı?
    if hasattr(fig, "savefig"):
        st.pyplot(fig)
    else:
        st.image(fig)


def render_result(result: AnalysisResult):
    icon, label, kind = VERDICT_UI[result.verdict]

    # 1) Karar rozeti
    getattr(st, kind)(f"{icon} **{result.method}**: {label}")

    # 2) Skor
    if result.verdict != Verdict.ERROR:
        c1, c2 = st.columns([1, 3])
        c1.metric("Sahtelik skoru", f"%{result.score * 100:.0f}")
        c2.progress(result.score)
        if result.elapsed_sec is not None:
            st.caption(f"⏱️ {result.elapsed_sec} sn")

    # 3) Bulgular
    if result.findings:
        st.markdown("**Bulgular**")
        for f in result.findings:
            st.markdown(f"- {f}")

    # 4) Görseller
    if result.figures:
        cols = st.columns(min(len(result.figures), 2))
        for i, (title, fig) in enumerate(result.figures.items()):
            with cols[i % len(cols)]:
                _show_figure(title, fig)

    # 5) Teknik detay
    if result.details:
        with st.expander("🔧 Teknik detaylar"):
            st.json(result.details, expanded=False)