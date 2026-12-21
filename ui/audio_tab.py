import streamlit as st
from modules import audio_model
from ui.components import run_module, run_all, render_result

MODULES = {"Audio AI": audio_model.analyze}


def render():
    info = st.session_state.file_info
    if not info or info["media_type"] != "audio":
        st.info("Soldaki menüden bir **ses dosyası** yükleyin.")
        return

    data, name = info["bytes"], info["name"]
    st.audio(data)

    if st.button("🚀 Analiz Et", key="aud_all", type="primary"):
        run_all(MODULES, data, name)

    res = st.session_state.results.get("Audio AI")
    if res:
        render_result(res)