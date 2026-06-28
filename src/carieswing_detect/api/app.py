from fastapi import FastAPI

app = FastAPI(
    title="CariesWing-Detect API",
    version="0.1.0",
)

@app.get("/")
def root():
    return {
        "project": "CariesWing-Detect",
        "status": "running",
    }
