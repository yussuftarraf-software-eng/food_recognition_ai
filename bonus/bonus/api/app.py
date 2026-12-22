"""Run from the repo root:  uvicorn app:app --app-dir api   then open http://127.0.0.1:8000/docs"""
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

import inference

MODELS = {}
MAX_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    for name in inference.available_models():   # loaded once, at startup
        MODELS[name] = inference.load_model(name)
    if not MODELS:
        raise RuntimeError(f"No models found in {inference.MODELS_DIR}")
    yield
    MODELS.clear()


app = FastAPI(title="Food Recognition API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "models": list(MODELS)}


@app.post("/predict")
async def predict(file: UploadFile = File(...),
                  model: str = Query(inference.DEFAULT_MODEL, description="See /health for loaded models")):
    if model not in MODELS:
        raise HTTPException(400, f"Unknown model '{model}'. Available: {list(MODELS)}")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(400, "The file is not a readable image")
    return {"model": model, "predictions": inference.top3(MODELS[model], model, img)}
