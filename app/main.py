from fastapi import FastAPI

app = FastAPI(title="MNIST Digit Recognition API")


@app.get("/ping")
def ping() -> dict:
    return {"status": "ok"}
