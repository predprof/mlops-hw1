# MLOps HW1 — Mosaic

Превращаем фотографию в мозаику с помощью [Mosaic-9 из ONNX Model Zoo](https://huggingface.co/onnxmodelzoo/mosaic-9).
Модель работает на CPU через `onnx.reference.ReferenceEvaluator`. Её можно вызвать
напрямую из Python или по HTTP через FastAPI.

## Установка

Из корня репозитория создай окружение с Python 3.13 и установи зависимости.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.txt
```

При первом запуске `model.py` скачает веса с Hugging Face в `models/mosaic-9.onnx`
(6,7 МБ) и проверит SHA-256. Дальше можно работать без интернета.

## Запуск веб-сервиса

В первом терминале запусти сервер из корня проекта.

```bash
.venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Uvicorn импортирует объект `app` из файла `api.py`. Как только модель загрузится,
сервер начнёт принимать запросы. Открой [документацию API](http://127.0.0.1:8000/docs)
или [описание входа и выхода Mosaic](http://127.0.0.1:8000/v2/models/mosaic).

Во втором терминале из той же папки отправь тестовую фотографию.

```bash
.venv/bin/python run.py --api
```

Результат появится в `results/chelsea_mosaic_api.png`. Для своей фотографии
используй `.venv/bin/python run.py --api photo.jpg -o results/my_mosaic.png`.
Чтобы остановить сервер, нажми Ctrl+C в первом терминале.

## Запуск без сервера

```bash
.venv/bin/python run.py
```

Результат появится в `results/chelsea_mosaic.png`. Оба режима используют одну
функцию `predict()` из `model.py`.

## REST API

Сервис реализует базовые методы [Open Inference Protocol v2](https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md).

| Метод | Путь | Что получит клиент |
|---|---|---|
| GET | `/v2` | Название и версию сервиса |
| GET | `/v2/health/live` | Подтверждение, что сервер отвечает |
| GET | `/v2/health/ready` | Готовность сервера принимать запросы к модели |
| GET | `/v2/models/mosaic` | Имена, типы и размеры входного и выходного массивов |
| GET | `/v2/models/mosaic/ready` | Готовность модели Mosaic |
| POST | `/v2/models/mosaic/infer` | Массив пикселей после обработки |

Для трёх методов модели можно явно указать версию, например
`/v2/models/mosaic/versions/1/infer`.

### Как фотография проходит через сервис

1. `run.py` учитывает поворот камеры, обрезает фото до квадрата по центру
   и масштабирует до 224 × 224 пикселей. Края прямоугольного снимка могут обрезаться.
2. Клиент отправляет JSON с полем `inputs`. В нём один вход `input1` типа `FP32`
   с формой `[1, 3, 224, 224]` — одна картинка, три канала RGB, высота и ширина.
   В `data` идут 150 528 чисел со значениями пикселей от 0 до 255. При плоской записи
   сначала идёт весь красный канал, затем зелёный, затем синий.
3. `protocol.py` проверяет структуру запроса и превращает плоский список или
   вложенный массив в NumPy-массив. При ошибке клиент получает HTTP 400 и JSON
   с полем `error`.
4. `api.py` вызывает `predict()` и возвращает в `outputs` массив `output1` той же
   формы. Если в запросе был `id`, он вернётся в ответе.
5. `run.py` восстанавливает изображение из чисел и сохраняет его в файл.

## Проверки

Тесты запускают приложение внутри Python. Отдельно поднимать Uvicorn не нужно.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

`requirements.txt` содержит зависимости сервера. `requirements-local.txt` дополнительно
устанавливает Pillow для работы с фотографиями и httpx2 для клиента и тестов.

Фото [Chelsea](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)
из scikit-image предоставил Stefan van der Walt (CC0).
