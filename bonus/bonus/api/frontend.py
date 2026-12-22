"""Run while the API is running:  streamlit run api/frontend.py"""
import requests
import streamlit as st

API = "http://127.0.0.1:8000"
st.title("Food Recognition")

try:
    models = requests.get(f"{API}/health", timeout=5).json()["models"]
except requests.RequestException:
    st.error("The API is not running. Start it first.")
    st.stop()

model = st.selectbox("Model", models, index=models.index("EfficientNetB0") if "EfficientNetB0" in models else 0)
file = st.file_uploader("Food photo", type=["jpg", "jpeg", "png"])
if file:
    st.image(file)
    r = requests.post(f"{API}/predict", params={"model": model},
                      files={"file": (file.name, file.getvalue(), file.type)}, timeout=60)
    if r.ok:
        for p in r.json()["predictions"]:
            st.progress(p["confidence"], text=f'{p["class"].replace("_", " ")}: {p["confidence"]:.1%}')
    else:
        st.error(r.json().get("detail", "Prediction failed"))
