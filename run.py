"""Локальный запуск Mosaic на фотографии."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from model import IMAGE_SIZE, predict

PROJECT_DIR = Path(__file__).parent


def stylize(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve():
        raise ValueError("Для результата выбери другой файл, чтобы сохранить оригинал")

    with Image.open(source) as photo:
        rgb = ImageOps.exif_transpose(photo).convert("RGB")
        square = ImageOps.fit(rgb, IMAGE_SIZE)

    # (высота, ширина, каналы) → (1, каналы, высота, ширина)
    pixels = np.asarray(square, dtype=np.float32)
    tensor = pixels.transpose(2, 0, 1)[None, ...]
    result = predict(tensor)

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
    args = parser.parse_args()

    output = args.output or PROJECT_DIR / "results" / f"{args.image.stem}_mosaic.png"
    try:
        stylize(args.image, output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Мозаика сохранена в {output}")


if __name__ == "__main__":
    main()
