# MLOps HW1 — Mosaic

Превращаем фотографию в мозаику с помощью [Mosaic-9 из ONNX Model Zoo](https://huggingface.co/onnxmodelzoo/mosaic-9).
Модель работает на CPU через `onnx.reference.ReferenceEvaluator`. Её можно вызвать
напрямую из Python или по HTTP через FastAPI.

## Запуск готового образа из GHCR

Для запуска нужен только Docker. Он сам выберет версию под AMD64 или ARM64.

```bash
docker pull ghcr.io/predprof/mlops-hw1:latest
docker run --rm --name mosaic -p 127.0.0.1:8000:8000 ghcr.io/predprof/mlops-hw1:latest
```

После запуска открой [описание модели](http://127.0.0.1:8000/v2/models/mosaic)
или [Swagger](http://127.0.0.1:8000/docs).

## Как работает CI/CD

Сценарий [GitHub Actions](.github/workflows/ci-cd.yml) состоит из двух заданий.

1. **Test and build** запускается для pull request в `main` и при обновлении `main`.
   Две машины с процессорами AMD64 и ARM64 параллельно выполняют тесты API,
   собирают Docker-образы и отправляют тестовую фотографию в работающие контейнеры.
   Каждый архив образа должен быть меньше 1 ГБ.
2. **Publish to GHCR** запускается только для `main` после успешных проверок
   на обеих архитектурах. GitHub выдаёт заданию временный `GITHUB_TOKEN` с правом
   публикации пакетов. Задание получает проверенные образы, отправляет их в GHCR
   и объединяет под общими тегами.

Тег `latest` указывает на последнюю успешную сборку. Для воспроизведения
конкретной версии подставь вместо `latest` полный SHA коммита.
Историю запусков и кнопку ручного запуска **Run workflow** можно найти
на [странице Actions](https://github.com/predprof/mlops-hw1/actions/workflows/ci-cd.yml).

## Сборка и запуск в Docker

Для запуска сервера достаточно Docker. В корне репозитория собери образ и запусти контейнер.

```bash
docker build -t mlops-hw1:latest .
docker run --rm --name mosaic -p 127.0.0.1:8000:8000 mlops-hw1:latest
```

При сборке Docker устанавливает зависимости из `requirements.txt`. Функция `load_model()`
скачивает и проверяет веса Mosaic, поэтому при запуске контейнеру не нужен интернет.
Виртуальное окружение, тесты, фотографии и локальные результаты исключены из сборки.

В другом терминале проверь готовность и посмотри, какие данные принимает модель.

```bash
curl -fsS http://127.0.0.1:8000/v2/health/ready
curl -fsS http://127.0.0.1:8000/v2/models/mosaic
```

Для обработки фото установи зависимости клиента по инструкции ниже и запусти
`.venv/bin/python run.py --api`. Если порт 8000 занят локальным Uvicorn, перед
запуском контейнера останови его сочетанием Ctrl+C. Контейнер можно остановить
той же комбинацией в терминале с `docker run`.

### На Mac с Colima

Если Docker запущен через профиль Colima `mlops`, выбери его для текущего терминала.
Первую команду можно пропустить, если виртуальная машина уже работает.

```bash
colima start --profile mlops --activate=false
export DOCKER_CONTEXT=colima-mlops
```

Для сборки сразу под ARM64 и AMD64 с установленным через Homebrew Buildx
вместо `docker build` можно выполнить команду ниже. Нужны поддержка обеих
архитектур и хранилище образов containerd.

```bash
docker-buildx build --platform linux/arm64,linux/amd64 --load -t mlops-hw1:latest .
```

Если образ уже собран, достаточно команды `docker run` из начала раздела.
Чтобы освободить память после работы, выполни `colima stop --profile mlops`.

## Установка для разработки и запуска клиента

Из корня репозитория создай окружение с Python 3.13 и установи зависимости.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.txt
```

При первом запуске `model.py` скачает веса с Hugging Face в `models/mosaic-9.onnx`
(6,7 МБ) и проверит SHA-256. Дальше можно работать без интернета.

## Запуск веб-сервиса без Docker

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
