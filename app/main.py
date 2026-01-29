from fastapi import FastAPI
from fastapi import UploadFile
from fastapi import File
from fastapi import HTTPException
from pydantic import BaseModel
from PIL import Image
from ml.model_def import Model
import numpy as np
import io
import random
import torch
import torch.nn as nn

app = FastAPI(title="MNIST Digit Recognition API")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = Model()
model.load_state_dict(torch.load("models/mnist_mlp.pt", map_location=device))
model.to(device)
model.eval()


def preprocess_image(content: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(content))
    image = image.convert("L")
    image = image.resize((28, 28), resample=Image.BILINEAR)

    pixels = np.array(image)
    pixels = pixels.astype("float32") / 255.0
    pixels = pixels.reshape(1, 28, 28)

    return pixels


@app.post("/upload-info")
async def upload_file_info(uploaded_file: UploadFile = File(...)) -> dict:
    content = await uploaded_file.read()
    try:
        pixels = preprocess_image(content)
    except Exception:
        raise HTTPException(status_code=400, detail="File is not an image")

    return {
        "file name": uploaded_file.filename,
        "shape": list(pixels.shape)
    }


@app.post("/predict")
async def predict(uploaded_file: UploadFile = File(...)) -> dict:
    content = await uploaded_file.read()
    try:
        pixels = preprocess_image(content)
    except Exception:
        raise HTTPException(status_code=400, detail="File is not an image")

    pixels = torch.from_numpy(pixels).float().to(device)

    with torch.no_grad():
        logits = model(pixels)
        prediction = logits.argmax(dim=1).item()

    return {
        "prediction": prediction,
    }
