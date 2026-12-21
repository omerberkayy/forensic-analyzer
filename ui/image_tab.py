import streamlit as st
from modules import ela, exif_analysis, image_model
from ui.components import run_module, run_all, render_result

MODULES = {
    "ELA": ela.analyze,
    "EXIF": exif_analysis.analyze,
    "Image AI": image_model.analyze,
}


def render():
    info = st.session_state.file_info
    if not info or info["media_type"] != "image":
        st.info("Soldaki menüden bir **fotoğraf** yükleyin.")
        return

    data, name = info["bytes"], info["name"]
    st.image(data, caption=name, width=450)

    if st.button("🚀 Tümünü Analiz Et", key="img_all", type="primary"):
        run_all(MODULES, data, name)

    tabs = st.tabs(list(MODULES.keys()))
    for tab, (mname, fn) in zip(tabs, MODULES.items()):
        with tab:
            if st.button(f"{mname} çalıştır", key=f"btn_{mname}"):
                run_module(mname, fn, data, name)
            res = st.session_state.results.get(mname)
            if res:
                render_result(res)
            else:
                st.caption("Henüz analiz çalıştırılmadı.")