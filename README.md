# mlops-listings

Учебный MLOps-проект по прогнозированию цены объявления о жилье.
Это задача регрессии. Основная метрика качества — MAE.

## Данные

Исходный CSV хранится в Yandex Object Storage по адресу
`s3://mlops26-course-bucket/prepared/listings.csv`.
Ноутбук читает данные напрямую из S3 через `boto3`.

## Доступ к данным в Google Colab

В разделе «Секреты» добавьте `AWS_ACCESS_KEY_ID` и
`AWS_SECRET_ACCESS_KEY`, затем разрешите ноутбуку доступ к обоим
секретам. Значения ключей выдаются в чате курса.

## Структура проекта

- `notebooks/01_training.ipynb` сравнивает случайный лес с прогнозом по медиане.
- `notebooks/02_pipeline.ipynb` обучает, сохраняет и проверяет sklearn Pipeline.
- `train.py` выполняет обучение и оценку на тестовой выборке.
- `api.py` загружает готовый Pipeline при запуске и возвращает предсказания.
- `Dockerfile.train`, `Dockerfile.api` и `compose.yaml` задают сборку и порядок запуска.

## Запуск через Docker Compose

Запустите Docker Desktop. В корне репозитория создайте локальный файл `.env` и подставьте ключи из чата курса.

```dotenv
AWS_ACCESS_KEY_ID=your_access_key_id
AWS_SECRET_ACCESS_KEY=your_secret_access_key
```

Команда запуска из корня репозитория

```bash
docker compose up --build
```

Сервис `train` читает данные из S3, удаляет полные дубли, делит объявления на train/test по `listing_id`, выводит MAE и сохраняет модель в именованный Docker volume. После завершения `train` с кодом `0` сервис `api` загружает `model.pkl`. API доступен по адресу `http://127.0.0.1:8000`.

## Пример предсказания

Когда в логе появится `Application startup complete`, отправьте запрос из второго терминала.

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data '{
    "latitude": 40.73,
    "longitude": -73.98,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "East Village",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Ответ содержит одно число в поле `prediction`. Интерактивная документация доступна на `http://127.0.0.1:8000/docs`.

Для остановки сервисов нажмите `Ctrl+C` в терминале с Compose и выполните `docker compose down`.

## ДЗ2

В `notebooks/03_mlflow.ipynb` сравниваются два запуска случайного леса.
Тестовый MAE составил 109,94 при `min_samples_leaf=3` и 108,21 при
`min_samples_leaf=6`. Параметры, метрики и обученные Pipeline записываются в MLflow.

### Тесты и CI

```bash
python -m pip install -r requirements-test.txt
pytest -q
```

Workflow `.github/workflows/tests.yml` запускает тесты при `push` и `pull_request`.

### Анализ прогнозов в Streamlit

```bash
python -m pip install -r requirements-streamlit.txt
streamlit run app.py
```

Выполните последнюю ячейку `notebooks/03_mlflow.ipynb` и распакуйте
`streamlit_predictions.zip`. Загрузите `predictions_base.csv` как базовую
выборку и `predictions_new.csv` как новую. Приложение также принимает другие
CSV с числовой колонкой `prediction`.
