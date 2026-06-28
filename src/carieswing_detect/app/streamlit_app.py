from io import BytesIO
from pathlib import Path

import plotly.express as px
import requests
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="CariesWing-Detect", layout="wide")

st.title("CariesWing-Detect")
st.write("Upload a bitewing radiograph and run caries detection.")

for key, default in {
    "result": None,
    "annotated_path": None,
    "json_text": None,
    "label_path": None,
    "image_bytes": None,
    "image_name": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def show_interactive_image(image_bytes: bytes, detections: list | None = None) -> None:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    fig = px.imshow(image)

    fig.update_layout(
        dragmode="pan",
        margin=dict(l=0, r=0, t=30, b=0),
        title="Interactive detection viewer",
        height=750,
    )

    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)

    if detections:
        for det in detections:
            x1, y1, x2, y2 = det["xyxy"]
            label = f"{det['class_name']} {det['confidence']:.2f}"

            fig.add_shape(
                type="rect",
                x0=x1,
                y0=y1,
                x1=x2,
                y1=y2,
                line=dict(width=3),
                fillcolor="rgba(0,0,0,0)",
            )

            fig.add_annotation(
                x=x1,
                y=y1,
                text=label,
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                bgcolor="rgba(255,255,255,0.75)",
                font=dict(size=13),
            )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displaylogo": False,
            "modeBarButtonsToAdd": ["drawrect", "eraseshape"],
        },
    )


uploaded_file = st.file_uploader(
    "Upload bitewing image",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
)

if uploaded_file is not None:
    current_bytes = uploaded_file.getvalue()

    if st.session_state.image_name != uploaded_file.name:
        st.session_state.result = None
        st.session_state.annotated_path = None
        st.session_state.json_text = None
        st.session_state.label_path = None
        st.session_state.image_bytes = current_bytes
        st.session_state.image_name = uploaded_file.name

    detections = None
    if st.session_state.result is not None:
        detections = st.session_state.result["detections"]

    show_interactive_image(st.session_state.image_bytes, detections)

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
