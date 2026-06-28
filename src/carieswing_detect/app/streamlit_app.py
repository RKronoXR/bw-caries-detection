from io import BytesIO
import zipfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000/predict"

CLASS_COLORS = {
    "E0": "#00BFFF",
    "E1": "#00FF7F",
    "E2": "#FFD700",
    "E3": "#FF8C00",
    "E4": "#FF0000",
    "N1": "#BA55D3",
    "N2": "#FF1493",
    "N3": "#8B0000",
}

st.set_page_config(page_title="CariesWing-Detect", layout="wide")

st.title("CariesWing-Detect")
st.write("Upload a bitewing radiograph and run caries detection. For the current model, start with confidence 0.25–0.30.")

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
            class_name = det["class_name"]
            conf = det["confidence"]
            label = f"{class_name} {conf:.2f}"
            color = CLASS_COLORS.get(class_name, "#00FFFF")

            fig.add_shape(
                type="rect",
                x0=x1,
                y0=y1,
                x1=x2,
                y1=y2,
                line=dict(color=color, width=3),
                fillcolor="rgba(0,0,0,0)",
            )

            fig.add_annotation(
                x=x1,
                y=y1,
                text=label,
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                bgcolor=color,
                font=dict(size=13, color="white"),
                opacity=0.85,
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

conf_threshold = st.slider(
    "Confidence threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05,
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
            data = {"conf": str(conf_threshold)}
            response = requests.post(API_URL, files=files, data=data, timeout=120)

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
    result = st.session_state.result
    detections = result["detections"]

    st.success(
        f"Detection completed. Detections: {result['num_detections']} "
        f"at conf={result['confidence_threshold']}"
    )

    st.subheader("Clinical dashboard")

    col1, col2, col3 = st.columns(3)
    col1.metric("Detections", result["num_detections"])
    col2.metric("Confidence threshold", result["confidence_threshold"])
    if detections:
        mean_conf = sum(d["confidence"] for d in detections) / len(detections)
        col3.metric("Mean confidence", f"{mean_conf:.2f}")
    else:
        col3.metric("Mean confidence", "N/A")

    if detections:
        df = pd.DataFrame(detections)
        df["confidence"] = df["confidence"].round(3)

        class_counts = (
            df.groupby("class_name")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )

        fig_counts = px.bar(
            class_counts,
            x="class_name",
            y="count",
            title="Detections by class",
            text="count",
        )
        fig_counts.update_layout(
            xaxis_title="Class",
            yaxis_title="Number of detections",
            showlegend=False,
        )
        st.plotly_chart(fig_counts, use_container_width=True)

        fig_conf = px.histogram(
            df,
            x="confidence",
            nbins=10,
            title="Confidence distribution",
        )
        fig_conf.update_layout(
            xaxis_title="Confidence",
            yaxis_title="Number of detections",
            showlegend=False,
        )
        st.plotly_chart(fig_conf, use_container_width=True)

        with st.expander("Show detection table"):
            st.dataframe(
                df[["class_name", "confidence", "xyxy"]],
                use_container_width=True,
            )
    else:
        st.info("No detections at the selected confidence threshold.")

    st.subheader("Downloads")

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

    binary_mask_path = Path(result["binary_mask_path"])
    class_mask_path = Path(result["class_mask_path"])

    if binary_mask_path.exists():
        st.download_button(
            "Download binary mask",
            data=binary_mask_path.read_bytes(),
            file_name="binary_mask.png",
            mime="image/png",
        )

    if class_mask_path.exists():
        st.download_button(
            "Download class mask",
            data=class_mask_path.read_bytes(),
            file_name="class_mask.png",
            mime="image/png",
        )

    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        if st.session_state.annotated_path is not None:
            annotated_path = Path(st.session_state.annotated_path)
            if annotated_path.exists():
                zip_file.write(annotated_path, arcname=f"annotated/{annotated_path.name}")

        zip_file.writestr("predictions/predictions.json", st.session_state.json_text)

        if st.session_state.label_path is not None:
            label_path = Path(st.session_state.label_path)
            if label_path.exists():
                zip_file.write(label_path, arcname=f"labels/{label_path.name}")

        binary_mask_path = Path(result["binary_mask_path"])
        class_mask_path = Path(result["class_mask_path"])

        if binary_mask_path.exists():
            zip_file.write(binary_mask_path, arcname="masks/binary_mask.png")

        if class_mask_path.exists():
            zip_file.write(class_mask_path, arcname="masks/class_mask.png")

    st.download_button(
        "Download all results ZIP",
        data=zip_buffer.getvalue(),
        file_name="carieswing_results.zip",
        mime="application/zip",
    )
