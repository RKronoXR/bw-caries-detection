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
    st.image(uploaded_file, caption="Uploaded image", use_container_width=True)

    if st.button("Run detection"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        response = requests.post(API_URL, files=files, timeout=120)

        if response.status_code == 200:
            result = response.json()
            st.success("Detection completed")
            st.json(result)
        else:
            st.error(f"API error: {response.status_code}")
            st.text(response.text)
