from fastapi import FastAPI
from fastapi import UploadFile
from fastapi import File
from fastapi import HTTPException
from pydantic import BaseModel
from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from PIL import Image
from PIL import ImageFilter

from ml.model_def import Model
import torch.nn.functional as F

import numpy as np
import io
import random
import torch

app = FastAPI(title="MNIST Digit Recognition API")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = Model()
model.load_state_dict(torch.load("models/mnist_mlp.pt", map_location=device))
model.to(device)
model.eval()

templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


def preprocess_image(content: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(content))
    image = image.convert("L")
    image = image.resize((28, 28), resample=Image.BILINEAR)
    image = image.filter(ImageFilter.GaussianBlur(radius=1))

    pixels = np.array(image)
    pixels = pixels.astype("float32") / 255.0
    pixels = pixels.reshape(1, 28, 28)

    return pixels


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    content = await file.read()

    try:
        pixels = preprocess_image(content)
    except Exception:
        raise HTTPException(status_code=400, detail="File is not an image")

    pixels = torch.from_numpy(pixels).float().to(device)

    with torch.no_grad():
        logits = model(pixels)
        probs = F.softmax(logits, dim=1)[0]
        pairs = [
            {"digit": i, "prob": float(probs[i].item())}
            for i in range(10)
        ]
        pairs.sort(key=lambda x: x["prob"], reverse=True)

    return {
        "prediction": int(pairs[0]["digit"]),
        "distribution": pairs
    }
