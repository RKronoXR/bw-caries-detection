import subprocess
import sys

subprocess.run(
    [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "src/carieswing_detect/app/streamlit_app.py",
        "--server.address",
        "0.0.0.0",
        "--server.port",
        "8501",
    ],
    check=True,
)
