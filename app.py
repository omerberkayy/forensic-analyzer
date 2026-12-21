import time
import streamlit as st
from core.utils import detect_media_type, sha256_of, check_size, MAX_MB
from ui import image_tab, audio_tab, summary_tab

st.set_page_config(page_title="Dijital Delil Analiz Sistemi",
                   page_icon="🔍", layout="wide")

# Oturum durumu başlangıç değerleri
st.session_state.setdefault("results", {})
st.session_state.setdefault("file_info", {})

st.title("🔍 Dijital Delil Sahtecilik Tespit Sistemi")

with st.sidebar:
    st.header("📁 Delil Yükle")
    uploaded = st.file_uploader(
        "Fotoğraf veya ses dosyası",
        type=["jpg", "jpeg", "png", "wav", "mp3", "flac", "m4a"])

    if uploaded is not None:
        data = uploaded.getvalue()
        media = detect_media_type(uploaded.name)

        if not check_size(data):
            st.error(f"Dosya {MAX_MB} MB sınırını aşıyor.")
        elif media is None:
            st.error("Desteklenmeyen dosya türü.")
        else:
            digest = sha256_of(data)
            # Yeni dosya geldiyse eski sonuçları temizle
            if st.session_state.file_info.get("sha256") != digest:
                st.session_state.results = {}
                st.session_state.file_info = {
                    "name": uploaded.name, "bytes": data,
                    "media_type": media, "sha256": digest,
                    "size": len(data),
                    "uploaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
    else:
        # Dosya kaldırıldıysa temizle
        st.session_state.file_info = {}
        st.session_state.results = {}

    info = st.session_state.file_info
    if info:
        st.success(f"✅ {info['name']}")
        st.caption(f"Tür: {info['media_type']} · {info['size']/1024:.0f} KB")
        st.caption(f"SHA-256: `{info['sha256'][:16]}...`")

tab_img, tab_aud, tab_sum = st.tabs(
    ["🖼️ Görüntü Analizi", "🎙️ Ses Analizi", "📊 Genel Sonuç"])
with tab_img:
    image_tab.render()
with tab_aud:
    audio_tab.render()
with tab_sum:
    summary_tab.render()