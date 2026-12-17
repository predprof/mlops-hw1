"""Формат запросов и ответов Mosaic по Open Inference Protocol v2."""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from model import IMAGE_SHAPE, INPUT_NAME, MODEL_NAME, OUTPUT_NAME

MODEL_ROUTE = f"/v2/models/{MODEL_NAME}"
MODEL_VERSION = "1"
INPUT = {"name": INPUT_NAME, "datatype": "FP32", "shape": list(IMAGE_SHAPE)}
OUTPUT = {**INPUT, "name": OUTPUT_NAME}


class WithParameters(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    parameters: dict[str, str | int | float | bool] | None = None


class InputTensor(WithParameters):
    name: str
    datatype: str
    shape: list[int]
    data: list = Field(description="Пиксели RGB в порядке NCHW, вложенным или плоским списком")

    def as_image(self) -> np.ndarray:
        """Принять плоский список пикселей или массив в форме [1, 3, 224, 224]."""
        if self.name != INPUT_NAME or self.datatype != INPUT["datatype"]:
            raise ValueError(f"Ожидается вход {INPUT_NAME} типа FP32")
        if self.shape != INPUT["shape"]:
            raise ValueError(f"Ожидается shape {INPUT['shape']}")

        try:
            pixels = np.asarray(self.data)
        except ValueError as error:
            raise ValueError("Некорректная структура массива data") from error

        if pixels.shape not in (IMAGE_SHAPE, (np.prod(IMAGE_SHAPE),)):
            raise ValueError("Размер data не соответствует shape")
        if not np.issubdtype(pixels.dtype, np.number):
            raise ValueError("В data должны быть числа")

        with np.errstate(over="ignore"):
            image = pixels.astype(np.float32).reshape(IMAGE_SHAPE)
        if not np.isfinite(image).all():
            raise ValueError("В data допустимы только конечные числа FP32")
        return image


class RequestedOutput(WithParameters):
    name: str


class InferenceRequest(WithParameters):
    id: str | None = None
    inputs: list[InputTensor] = Field(min_length=1, max_length=1)
    outputs: list[RequestedOutput] | None = None

    def image(self) -> np.ndarray:
        if self.outputs and [item.name for item in self.outputs] != [OUTPUT_NAME]:
            raise ValueError(f"Модель поддерживает один выход {OUTPUT_NAME}")
        return self.inputs[0].as_image()
