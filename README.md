# ML/DLOps: ДЗ1 и ДЗ2

Каспер Семен Михайлович

Предсказание цены жилья по характеристикам объявления. Данные читаются из
`s3://mlops26-course-bucket/prepared/listings.csv` через boto3.

## Модель

Числовые пропуски заполняются медианой, категориальные - модой. Категории
кодируются OneHotEncoder. Модель - RandomForest для log1p(price), прогноз
возвращается в исходную шкалу. Предобработка и модель объединены в Pipeline.

После удаления дублей осталось 19 191 строка. Разделение сделано по listing_id,
чтобы снимки одного объявления не попали в разные части: train 15 299,
test 3 892, random_state=42. Все преобразования обучаются только на train.

Результат в ноутбуке на test: MAE = 91.69, RMSE = 349.13, R² = 0.226.
У базового прогноза медианой MAE = 150.19. Большие ошибки остаются на дорогом жилье.

## Файлы

- `01_training.ipynb` - чтение данных, подготовка и обучение.
- `02_pipeline.ipynb` - Pipeline, pickle и прогноз после загрузки.
- `utils.py` - общие функции; `train.py` - обучение; `api.py` - FastAPI.
- Два Dockerfile и `compose.yaml` - запуск обучения и API с общим volume.

## Запуск

Нужны Docker и Docker Compose. Скопируйте `.env.example` в `.env`, заполните
`AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` ключами из чата курса.
Остальные настройки S3 уже указаны в шаблоне. `.env` не загружается в Git.

```powershell
docker compose up --build
```

Сначала train сохраняет `/models/model.pkl` и завершается. Затем API загружает
модель из того же volume без повторного обучения. Порт API - 8000.

Пример запроса в PowerShell:

```powershell
$body = '{"instances":[{"latitude":51.51,"longitude":-0.13,"accommodates":2,"bathrooms":1,"bedrooms":1,"beds":1,"minimum_nights":2,"neighbourhood_cleansed":"Westminster","property_type":"Entire rental unit","room_type":"Entire home/apt"}]}'
Invoke-RestMethod http://localhost:8000/predict -Method Post -ContentType 'application/json' -Body $body
```

Ответ содержит список прогнозов в поле `predictions`. Документация: `http://localhost:8000/docs`.
Для остановки: `docker compose down`.

## Ноутбуки и локальный запуск

Python 3.13, команды из корня проекта, S3 настраивается через тот же `.env`:

```powershell
python -m pip install -r requirements.txt
python -m pip install notebook==7.5.3
python -m notebook
```

Выполните ячейки каждого ноутбука сверху вниз. Второй создаёт `models/model.pkl`.
Без Jupyter можно выполнить `python train.py`, затем `uvicorn api:app --port 8000`.

Оба ноутбука, API и запуск через Docker Compose проверены.

## ДЗ2. MLflow

```powershell
python -m pip install -r requirements-hw2.txt
python -m notebook
```

Запустите `03_mlflow.ipynb` сверху вниз. Нужен тот же `.env` с доступом к S3.
Сравниваются два леса из 160 деревьев с минимальным листом 2 и 5.
MLflow записывает параметры, MAE/RMSE/R² и полный Pipeline как pickle-артефакт.
В ноутбуке показаны таблица двух запусков и проверка загруженного артефакта.
База `mlflow.db`, модели и артефакты создаются локально. Отдельный сервер не нужен.

Выполненный ноутбук: MAE 91.693 у A (лист 2) и 91.604 у B (лист 5).
Встроенные результаты можно посмотреть на GitHub без ключей S3.

## Тесты

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Проверяются mock-чтение S3, подготовка и разделение данных, Pipeline,
pickle и API через TestClient. Используются маленькие искусственные данные.
Доступ к S3, Docker и полное обучение для тестов не нужны.

Тот же pytest запускается в GitHub Actions при push и pull_request.
[Результаты CI](https://github.com/semenkasper03/ML-DLOps-HW/actions/workflows/tests.yml).

## Streamlit

```powershell
streamlit run app.py
```

Приложение сравнивает два CSV с числовой колонкой `prediction`:
число строк, среднее, медиану, разброс, гистограмму и накопленную долю.
Можно загрузить свои файлы или открыть встроенный пример.
В `examples/` лежат реальные прогнозы A на тестовых снимках 21 марта
и 17 сентября 2026 года, 1177 и 1328 строк. Они пересоздаются в конце
MLflow-ноутбука. Разные распределения не доказывают ухудшение качества:
состав объявлений в двух снимках тоже различается.

## Дополнительное задание: статистика

`04_statistics.ipynb` независимо читает S3 и обучает те же A и B.
H0: средняя абсолютная ошибка объявления одинакова. H1: отличается.
Уровень значимости 0.05. Сначала ошибки усредняются по снимкам каждого
listing_id, затем сравниваются 1798 тестовых объявлений с одинаковым весом.

Парный bootstrap по объявлениям, 9999 повторений, basic 95% интервал.
Разность ошибки A минус B: 0.073. Интервал: [-0.909; 1.065].
Ноль внутри интервала, поэтому убедительного преимущества B не получили.
Небольшое снижение обычной MAE ещё не означает надёжного улучшения.
В основной модели оставлен вариант A из ДЗ1.

Вывод относится к этим двум моделям и фиксированному train. Изменение
результата при другом обучающем наборе или на будущих датах здесь не оценивалось.
