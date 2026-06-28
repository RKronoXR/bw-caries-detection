from pathlib import Path

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="CariesWing-Detect", layout="wide")

st.title("CariesWing-Detect")
st.write("Upload a bitewing radiograph and run caries detection.")

uploaded_file = st.file_uploader(
    "Upload bitewing image",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
)

if uploaded_file is not None:
    image_slot = st.empty()
    image_slot.image(uploaded_file, caption="Uploaded image", use_container_width=True)

    if st.button("Run detection"):
        with st.spinner("Running caries detection..."):
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type,
                )
            }
            response = requests.post(API_URL, files=files, timeout=120)

        if response.status_code != 200:
            st.error(f"API error: {response.status_code}")
            st.text(response.text)
            st.stop()

        result = response.json()
        output_dir = Path(result["output_dir"])

        annotated_images = sorted(
            list(output_dir.glob("*.png"))
            + list(output_dir.glob("*.jpg"))
            + list(output_dir.glob("*.jpeg"))
        )

        st.success(f"Detection completed. Detections: {result['num_detections']}")

        if annotated_images:
            annotated_path = annotated_images[0]

            image_slot.image(
                str(annotated_path),
                caption="Annotated image",
                use_container_width=True,
            )

            st.download_button(
                "Download annotated image",
                data=annotated_path.read_bytes(),
                file_name=annotated_path.name,
                mime="image/png",
            )

        st.download_button(
            "Download JSON",
            data=response.text,
            file_name="predictions.json",
            mime="application/json",
        )

        label_files = sorted((output_dir / "labels").glob("*.txt"))
        if label_files:
            label_path = label_files[0]
            st.download_button(
                "Download YOLO TXT",
                data=label_path.read_text(),
                file_name=label_path.name,
                mime="text/plain",
            )
