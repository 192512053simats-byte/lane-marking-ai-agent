from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from agent import LaneMarkingAgent


st.set_page_config(page_title="Lane Marking AI Agent", layout="wide")
st.title("Lane Marking Detection AI Agent")
st.caption("Detects lane markings and adapts preprocessing for clear, foggy, rainy and night road scenes.")

weights = Path("weights/lane_unet.pt")
agent = LaneMarkingAgent(str(weights) if weights.exists() else None)

uploaded = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded:
    encoded = np.frombuffer(uploaded.read(), dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    try:
        result = agent.detect(image_bgr)

        col1, col2, col3 = st.columns(3)
        col1.metric("Estimated condition", result.weather.title())
        col2.metric("Detection confidence", f"{result.confidence * 100:.1f}%")
        col3.metric("Lane-pixel ratio", f"{result.lane_pixel_ratio * 100:.2f}%")

        if not result.used_ai_model:
            st.warning(
                "No trained weights were found. The app is using the OpenCV fallback. "
                "Train the U-Net and save weights/lane_unet.pt for AI inference."
            )

        left, right = st.columns(2)
        left.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Input image", use_container_width=True)
        right.image(cv2.cvtColor(result.overlay, cv2.COLOR_BGR2RGB), caption="Detected lane markings", use_container_width=True)

        st.image(result.mask, caption="Binary lane mask", clamp=True, use_container_width=True)

    except Exception as exc:
        st.error(f"Detection failed: {exc}")
