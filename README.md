# MLOps HW1 — Mosaic

Скрипт превращает фотографию в мозаику с помощью [Mosaic-9 из ONNX Model Zoo](https://huggingface.co/onnxmodelzoo/mosaic-9).
Модель работает на CPU через `onnx.reference.ReferenceEvaluator`.

## Установка

Из корня репозитория создай окружение с Python 3.13 и установи зависимости.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.txt
```

## Запуск

Для проверки на фотографии из проекта выполни одну команду.

```bash
.venv/bin/python run.py
```

При первом запуске скрипт скачает веса с Hugging Face в `models/mosaic-9.onnx` (6,7 МБ)
и проверит SHA-256. Дальше можно работать без интернета.
Результат появится в `results/chelsea_mosaic.png`.

Чтобы обработать свою фотографию, укажи путь к ней. Параметр `-o` задаёт файл результата.

```bash
.venv/bin/python run.py "photo.jpg" -o results/my_mosaic.png
```

## Как это работает

1. `run.py` учитывает поворот камеры, обрезает фото до квадрата по центру
   и масштабирует до 224 × 224 пикселей. Края прямоугольного снимка могут обрезаться.
2. `model.py` принимает массив RGB со значениями от 0 до 255. Форма `[1, 3, 224, 224]`
   означает одну картинку, три цветовых канала, высоту и ширину. Модель возвращает массив такой же формы.
3. `run.py` преобразует результат в картинку и сохраняет её. Для работы с файлами
   используется Pillow из `requirements-local.txt`. Зависимости самой модели перечислены в `requirements.txt`.

Фото [Chelsea](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)
из scikit-image предоставил Stefan van der Walt (CC0).
