import tempfile

import streamlit as st
from PIL import Image

from cvdcheck.chart_detector import is_chart

st.title("Vérificateur d'accessibilité daltonisme")

file = st.file_uploader("Envoie ton graphique", type=["png", "jpg", "jpeg"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Image originale")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img.save(tmp.name)
        check = is_chart(tmp.name)

    if not check.is_chart:
        st.error("Ce fichier ne semble pas être un graphique.")
        for r in check.reasons:
            st.write("- " + r)
        st.stop()

    st.success(f"Graphique détecté (confiance {check.score:.0%})")
