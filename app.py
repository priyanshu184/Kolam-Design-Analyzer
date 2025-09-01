# app.py
import streamlit as st
from PIL import Image
import numpy as np
import cv2
from analyzer import preprocess_image, detect_dots, trace_lines, recreate_kolam

st.set_page_config(layout="wide")
st.title("🎨 Kolam Design Analyzer and Recreator")
st.write("A Smart India Hackathon Project to analyze and understand traditional Kolam art.")

# Create columns for layout
col1, col2, col3 = st.columns(3)

with col1:
    st.header("1. Upload Image")
    uploaded_file = st.file_uploader("Choose a Kolam image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Convert the uploaded file to an OpenCV image
    pil_image = Image.open(uploaded_file)
    original_image_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    with col1:
        st.image(pil_image, caption="Original Kolam", use_column_width=True)

    # --- Analysis Pipeline ---
    binary_image, original_with_info = preprocess_image(cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR))
    dots = detect_dots(binary_image)
    lines = trace_lines(binary_image, dots)
    
    # Get dimensions for the new canvas
    h, w, _ = original_with_info.shape
    recreated_image = recreate_kolam(dots, lines, w, h)

    with col2:
        st.header("2. Analysis")
        # Draw detected dots on the original image for visualization
        for (x, y) in dots:
            cv2.circle(original_with_info, (x, y), 10, (0, 255, 0), 2) # Green circles on dots
        st.image(original_with_info, caption=f"Detected {len(dots)} Dots", use_column_width=True, channels="BGR")

    with col3:
        st.header("3. Recreation")
        st.image(recreated_image, caption="Digitally Recreated Kolam", use_column_width=True, channels="BGR")