"""Обработка фотографии локально или через FastAPI."""

import argparse
from pathlib import Path

import httpx2
import numpy as np
from PIL import Image, ImageOps

from model import IMAGE_SIZE, predict
from protocol import INPUT, MODEL_ROUTE

PROJECT_DIR = Path(__file__).parent
SERVER = "http://127.0.0.1:8000"


def predict_via_api(image: np.ndarray) -> np.ndarray:
    """Отправить пиксели на сервер и восстановить массив из ответа."""
    payload = {"inputs": [{**INPUT, "data": image.ravel().tolist()}]}
    response = httpx2.post(f"{SERVER}{MODEL_ROUTE}/infer", json=payload, timeout=60)
    if response.is_error:
        raise ValueError(response.json()["error"])
    output = response.json()["outputs"][0]
    return np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])


def stylize(source: Path, destination: Path, via_api: bool = False) -> None:
    if source.resolve() == destination.resolve():
        raise ValueError("Для результата выбери другой файл, чтобы сохранить оригинал")

    with Image.open(source) as photo:
        rgb = ImageOps.exif_transpose(photo).convert("RGB")
        square = ImageOps.fit(rgb, IMAGE_SIZE)

    # (высота, ширина, каналы) → (1, каналы, высота, ширина)
    pixels = np.asarray(square, dtype=np.float32)
    tensor = pixels.transpose(2, 0, 1)[None, ...]
    result = predict_via_api(tensor) if via_api else predict(tensor)

    output_pixels = result[0].transpose(1, 2, 0).clip(0, 255).astype(np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output_pixels).save(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Стилизовать фотографию под мозаику")
    parser.add_argument(
        "image",
        type=Path,
        nargs="?",
        default=PROJECT_DIR / "examples" / "chelsea.png",
        help="путь к фотографии (по умолчанию — пример из проекта)",
    )
    parser.add_argument("-o", "--output", type=Path, help="куда сохранить картинку")
    parser.add_argument("--api", action="store_true", help=f"обработать через {SERVER}")
    args = parser.parse_args()

    suffix = "mosaic_api" if args.api else "mosaic"
    output = args.output or PROJECT_DIR / "results" / f"{args.image.stem}_{suffix}.png"
    try:
        stylize(args.image, output, via_api=args.api)
    except httpx2.ConnectError:
        parser.error(f"Нет соединения с {SERVER}. Запусти сервер командой uvicorn api:app")
    except (OSError, ValueError, httpx2.RequestError) as error:
        parser.error(str(error))
    print(f"Мозаика сохранена в {output}")


if __name__ == "__main__":
    main()
