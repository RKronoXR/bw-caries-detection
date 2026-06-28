from pathlib import Path

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="CariesWing-Detect", layout="wide")

st.title("CariesWing-Detect")
st.write("Upload a bitewing radiograph and run caries detection.")

if "result" not in st.session_state:
    st.session_state.result = None

if "annotated_path" not in st.session_state:
    st.session_state.annotated_path = None

if "json_text" not in st.session_state:
    st.session_state.json_text = None

if "label_path" not in st.session_state:
    st.session_state.label_path = None

uploaded_file = st.file_uploader(
    "Upload bitewing image",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
)

if uploaded_file is not None:
    if st.session_state.annotated_path is not None:
        st.image(
            str(st.session_state.annotated_path),
            caption="Annotated image",
            use_container_width=True,
        )
    else:
        st.image(
            uploaded_file,
            caption="Uploaded image",
            use_container_width=True,
        )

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

        label_files = sorted((output_dir / "labels").glob("*.txt"))

        st.session_state.result = result
        st.session_state.json_text = response.text
        st.session_state.annotated_path = annotated_images[0] if annotated_images else None
        st.session_state.label_path = label_files[0] if label_files else None

        st.rerun()

if st.session_state.result is not None:
    st.success(
        f"Detection completed. Detections: {st.session_state.result['num_detections']}"
    )

    if st.session_state.annotated_path is not None:
        annotated_path = Path(st.session_state.annotated_path)

        st.download_button(
            "Download annotated image",
            data=annotated_path.read_bytes(),
            file_name=annotated_path.name,
            mime="image/png",
        )

    st.download_button(
        "Download JSON",
        data=st.session_state.json_text,
        file_name="predictions.json",
        mime="application/json",
    )

    if st.session_state.label_path is not None:
        label_path = Path(st.session_state.label_path)

        st.download_button(
            "Download YOLO TXT",
            data=label_path.read_text(),
            file_name=label_path.name,
            mime="text/plain",
        )
