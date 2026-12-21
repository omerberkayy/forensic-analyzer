import streamlit as st
import pandas as pd


def render():
    results = st.session_state.results
    if not results:
        st.info("Henüz analiz yapılmadı.")
        return

    rows = [{"Yöntem": r.method,
             "Skor": f"%{r.score * 100:.0f}",
             "Karar": r.verdict.value,
             "Süre (sn)": r.elapsed_sec} for r in results.values()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    # TODO Aşama 3: genel risk skoru, grafik, rapor indirme