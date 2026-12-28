"""Minimal Streamlit client for the EcoSort API. Extended in Phase 2."""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")


def call_api(method: str, path: str, api_key: str, **kwargs) -> dict | None:
    """Call the API and display any error. Return None on failure."""
    try:
        response = requests.request(
            method, f"{API_URL}{path}", headers={"X-API-Key": api_key}, timeout=30, **kwargs
        )
        if response.ok:
            return response.json()
        st.error(f"API error {response.status_code}: {response.text}")
    except (requests.RequestException, UnicodeError) as exc:
        st.error(f"API call failed: {exc}")
    return None


st.set_page_config(page_title="EcoSort")
st.title("EcoSort")

key = st.sidebar.text_input("API key", type="password")
if not key:
    st.info("Enter an API key in the sidebar.")
    st.stop()

predict_tab, usage_tab, drift_tab = st.tabs(["Prediction", "Usage", "Drift"])

with predict_tab:
    upload = st.file_uploader("Waste image", type=["jpg", "jpeg", "png", "webp"])
    if upload is not None:
        st.image(upload, width=300)
        if st.button("Classify"):
            files = {"file": (upload.name, upload.getvalue(), upload.type)}
            result = call_api("POST", "/predict", key, files=files)
            if result:
                st.metric(result["predicted_class"], f"{result['confidence']:.1%}")
                st.bar_chart(result["probabilities"])
                st.caption(f"{result['model_version']} - {result['latency_ms']:.2f} ms")

with usage_tab:
    if st.button("Load usage"):
        result = call_api("GET", "/usage", key)
        if result:
            st.dataframe(result["usage"])

with drift_tab:
    if st.button("Load drift report"):
        result = call_api("GET", "/drift", key)
        if result:
            st.json(result)
