from fastapi import FastAPI
from fastapi import UploadFile
from fastapi import File
from fastapi import HTTPException
from pydantic import BaseModel
from PIL import Image

import numpy as np
import io

app = FastAPI(title="MNIST Digit Recognition API")


@app.get("/ping")
def health_check() -> dict:
    return {"status": "ok"}


class SquareRequest(BaseModel):
    number: int


class SquareResponse(BaseModel):
    result: int


@app.post("/square", response_model=SquareResponse)
def calculate_square(request: SquareRequest) -> SquareResponse:
    squared_number = request.number ** 2
    return SquareResponse(result=squared_number)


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
        "filename": uploaded_file.filename,
        "size_bytes": len(content),
        "shape": pixels.shape,
        "min_pixel": float(pixels.min()),
        "max_pixel": float(pixels.max()),
    }
