"""HTTP-сервис Mosaic. Запуск из корня проекта: uvicorn api:app."""

from contextlib import asynccontextmanager
from threading import Lock

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from model import MODEL_NAME, load_model, predict
from protocol import INPUT, MODEL_ROUTE, MODEL_VERSION, OUTPUT, InferenceRequest

VERSION_ROUTE = f"{MODEL_ROUTE}/versions/{MODEL_VERSION}"
inference_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Uvicorn начнёт принимать запросы только после успешной загрузки модели.
    load_model()
    yield


app = FastAPI(title="Mosaic", version="1.0", lifespan=lifespan)


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    first = exc.errors()[0]
    field = ".".join(map(str, first["loc"]))
    return JSONResponse({"error": f"{field}: {first['msg']}"}, status_code=400)


@app.exception_handler(Exception)
async def server_error(request: Request, exc: Exception):
    return JSONResponse({"error": "Внутренняя ошибка сервера"}, status_code=500)


@app.get("/v2")
async def server_metadata():
    return {"name": app.title, "version": app.version, "extensions": []}


@app.get("/v2/health/live")
async def server_live():
    return {"live": True}


@app.get("/v2/health/ready")
async def server_ready():
    return {"live": True, "ready": True}


@app.get(MODEL_ROUTE)
@app.get(VERSION_ROUTE, include_in_schema=False)
async def model_metadata():
    return {
        "name": MODEL_NAME,
        "versions": [MODEL_VERSION],
        "platform": "onnx_onnxv1",
        "inputs": [INPUT],
        "outputs": [OUTPUT],
    }


@app.get(f"{MODEL_ROUTE}/ready")
@app.get(f"{VERSION_ROUTE}/ready", include_in_schema=False)
async def model_ready():
    return {"name": MODEL_NAME, "ready": True}


@app.post(f"{MODEL_ROUTE}/infer")
@app.post(f"{VERSION_ROUTE}/infer", include_in_schema=False)
def infer(request: InferenceRequest):
    try:
        image = request.image()
        # Один экземпляр модели выполняет по одному запросу за раз.
        with inference_lock, np.errstate(over="raise", invalid="raise"):
            result = predict(image)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except FloatingPointError as error:
        raise HTTPException(400, "Значения пикселей привели к переполнению FP32") from error

    if not np.isfinite(result).all():
        raise HTTPException(400, "Модель получила недопустимые значения пикселей")

    response = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "outputs": [{**OUTPUT, "data": result.ravel().tolist()}],
    }
    if request.id is not None:
        response["id"] = request.id
    return JSONResponse(response)
