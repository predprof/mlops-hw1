"""Запуск Mosaic на одном RGB-изображении в формате ONNX."""

from functools import cache
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from onnx.reference import ReferenceEvaluator

MODEL_NAME = "mosaic"
INPUT_NAME = "input1"
OUTPUT_NAME = "output1"
IMAGE_SIZE = (224, 224)
IMAGE_SHAPE = (1, 3, *IMAGE_SIZE)
MODEL_PATH = Path(__file__).parent / "models" / "mosaic-9.onnx"
MODEL_URL = f"https://huggingface.co/onnxmodelzoo/mosaic-9/resolve/main/{MODEL_PATH.name}"
MODEL_SHA256 = "fa646dedade881243f8d5a2ceb7de2b93675b21fc24f7482894ac4851a9a0a47"


@cache
def load_model() -> ReferenceEvaluator:
    """Скачать веса при первом запуске и один раз загрузить модель в память."""
    if not MODEL_PATH.exists():
        with urlopen(MODEL_URL, timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError("Контрольная сумма скачанной модели не совпала")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODEL_PATH.write_bytes(data)

    return ReferenceEvaluator(str(MODEL_PATH))


def predict(image: np.ndarray) -> np.ndarray:
    """На входе и выходе один тензор float32 в порядке N, C, H, W."""
    if image.shape != IMAGE_SHAPE or image.dtype != np.float32:
        raise ValueError(f"Ожидается массив float32 размера {IMAGE_SHAPE}")

    return load_model().run([OUTPUT_NAME], {INPUT_NAME: image})[0]
