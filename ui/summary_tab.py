# ui/summary_tab.py  -  Genel Sonuç sekmesi
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from core.common import Verdict
from core.risk import WEIGHTS, compute_overall, top_findings
from ui.components import VERDICT_UI

LEVEL_UI = {
    "Düşük": ("🟢", "success"),
    "Orta": ("🟡", "warning"),
    "Yüksek": ("🔴", "error"),
}
BAR_COLORS = ("#2a9d8f", "#e9c46a", "#e76f51")   # düşük / orta / yüksek


def _bar_color(score: float) -> str:
    return BAR_COLORS[0] if score < 0.35 else BAR_COLORS[1] if score < 0.65 else BAR_COLORS[2]


def _module_chart(results: dict, order: list) -> Figure:
    """Modül başına sahtelik skoru, 0.35 / 0.65 eşik çizgileriyle."""
    names = [n for n in order if n in results and results[n].verdict not in
             (Verdict.ERROR, Verdict.INCONCLUSIVE)]
    fig = Figure(figsize=(7, 0.7 * max(len(names), 1) + 1.2))   # pyplot kullanma: bellek sızmaz
    ax = fig.subplots()
    scores = [results[n].score for n in names]
    ax.barh(names, scores, color=[_bar_color(s) for s in scores], height=0.55)
    for x in (0.35, 0.65):
        ax.axvline(x, color="#888888", linestyle="--", linewidth=1)
    for y, s in enumerate(scores):
        ax.text(min(s + 0.02, 0.9), y, f"%{s * 100:.0f}", va="center", fontsize=10)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Sahtelik skoru (0 = gerçek, 1 = sahte)")
    fig.tight_layout()
    return fig


def _results_table(results: dict, overall: dict, order: list) -> pd.DataFrame:
    rows = []
    for name in order:
        r = results.get(name)
        if r is None:
            continue
        w = overall["contributions"].get(name, {}).get("weight")
        rows.append({
            "Yöntem": name,
            "Skor": f"%{r.score * 100:.0f}" if r.verdict != Verdict.ERROR else "-",
            "Karar": VERDICT_UI[r.verdict][1],
            "Ağırlık": f"%{w * 100:.0f}" if w is not None else "hesaba katılmadı",
            "Süre (sn)": r.elapsed_sec if r.elapsed_sec is not None else "-",
        })
    return pd.DataFrame(rows)


def _report_section(info: dict, results: dict, overall: dict):
    st.subheader("📄 Adli rapor")
    try:
        from report.pdf_report import generate_report   # Paket 5
    except ImportError:
        st.caption("PDF rapor modülü (Paket 5, report/pdf_report.py) henüz eklenmedi.")
        return

    cache = st.session_state.get("report_cache")
    if st.button("Raporu oluştur", key="make_report"):
        try:
            with st.spinner("Rapor hazırlanıyor..."):
                pdf = generate_report(info, results, overall)
            st.session_state["report_cache"] = {"sha256": info["sha256"], "pdf": pdf}
            cache = st.session_state["report_cache"]
        except Exception as e:     # rapor hatası uygulamayı çökertmesin
            st.error(f"Rapor oluşturulamadı: {e}")
            return

    if cache and cache["sha256"] == info["sha256"]:
        st.download_button("⬇️ Raporu indir (PDF)", data=cache["pdf"],
                           file_name=f"adli_rapor_{info['sha256'][:8]}.pdf",
                           mime="application/pdf", key="dl_report")


def render():
    info = st.session_state.get("file_info") or {}
    results = st.session_state.get("results") or {}

    if not info:
        st.info("Soldaki menüden bir delil dosyası yükleyin.")
        return
    if not results:
        st.info("Henüz analiz yapılmadı. İlgili sekmeden **Analiz Et** düğmesine basın.")
        return

    media = info.get("media_type", "image")
    order = list(WEIGHTS.get(media, {})) + [n for n in results if n not in WEIGHTS.get(media, {})]
    overall = compute_overall(results, media)

    # --- Genel skor ---
    if overall["score"] is None:
        st.warning("**Yeterli veri yok.** " + " ".join(overall["notes"]))
    else:
        icon, kind = LEVEL_UI[overall["level"]]
        getattr(st, kind)(f"{icon} **Genel risk seviyesi: {overall['level']}**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Genel risk skoru", f"%{overall['score'] * 100:.0f}")
        c2.metric("Kullanılan yöntem", f"{len(overall['used'])} / {len(WEIGHTS.get(media, {}))}")
        c3.metric("Yöntemler arası uyum", overall["agreement_label"])
        st.progress(overall["score"])

    for note in overall["notes"] if overall["score"] is not None else []:
        st.caption(f"⚠️ {note}")

    # --- Modül karşılaştırması ---
    if overall["used"]:
        st.subheader("Yöntemlere göre skorlar")
        st.pyplot(_module_chart(results, order))
    st.dataframe(_results_table(results, overall, order), hide_index=True)

    if overall["excluded"]:
        with st.expander("Hesaba katılmayan yöntemler"):
            for name, why in overall["excluded"].items():
                st.markdown(f"- **{name}:** {why}")

    # --- Önemli bulgular ---
    findings = top_findings(results)
    if findings:
        st.subheader("En önemli bulgular")
        for method, text in findings:
            st.markdown(f"- **{method}:** {text}")

    # --- Delil bütünlüğü ---
    st.subheader("🔒 Delil bütünlüğü")
    st.markdown(f"**Dosya:** {info.get('name')}  \n"
                f"**Yükleme zamanı:** {info.get('uploaded_at', '-')}  \n"
                f"**SHA-256:** `{info.get('sha256', '-')}`")

    _report_section(info, results, overall)

    st.caption("Bu sistem bir ön eleme aracıdır; sonuçlar kesin kanıt değildir ve uzman "
               "görüşünün yerine geçmez. Yöntemler hatalı pozitif ve negatif üretebilir.")
