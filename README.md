# ML Project - Otto Group Product Classification

**Студент:** Щагин Дмитрий Юрьевич

**Группа:** БИВ233

## Описание задачи

**Задача:** многоклассовая классификация товарной категории по анонимизированным числовым признакам продукта.

**Датасет:** [Otto Group Product Classification Challenge](https://www.kaggle.com/competitions/otto-group-product-classification-challenge).

**Целевая метрика:** multiclass log loss. Это основная метрика соревнования: модель должна выдавать вероятности для 9 классов, а не только номер класса. Дополнительно считаются accuracy и macro F1 для интерпретации качества и контроля дисбаланса классов.

## Структура репозитория

```text
.
├── data
│   ├── raw                     # Исходные Kaggle CSV, не коммитятся
│   └── processed               # Метрики, summary и submission, не коммитятся
├── models                      # Сохраненные модели, не коммитятся
├── app
│   └── streamlit_app.py        # CP3: локальный Streamlit-интерфейс
├── notebooks
│   ├── 01_eda.ipynb            # EDA, очистка, визуализации, выводы
│   ├── 02_baseline.ipynb       # Baseline-модель без feature engineering
│   └── 03_experiments.ipynb    # CP2: модели, подбор параметров, PCA, ансамбль
├── presentation                # Материалы для защиты
├── report
│   ├── images                  # Графики для отчета
│   └── report.md               # Отчет по проекту
├── src
│   ├── baseline.py             # Baseline-модель
│   ├── api.py                  # CP3: FastAPI-сервис
│   ├── build_report_pdf.py     # Сборка report/report.pdf
│   ├── config.py               # Пути и random seed
│   ├── data.py                 # Загрузка, валидация, summary
│   ├── download_data.py        # Загрузка и распаковка данных через Kaggle CLI
│   ├── eda.py                  # Первичные визуализации
│   ├── experiments.py          # CP2-эксперименты и финальная модель
│   ├── interpretability.py     # Permutation importance для отчета
│   └── prediction.py           # Общая логика предсказаний для API/UI
├── tests
│   └── test_pipeline.py        # Тесты базовой логики
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Главные артефакты

- [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) — анализ датасета, пропуски, дубли, типы, выбросы, визуализации и split.
- [`notebooks/02_baseline.ipynb`](notebooks/02_baseline.ipynb) — baseline `StandardScaler + LogisticRegression`.
- [`notebooks/03_experiments.ipynb`](notebooks/03_experiments.ipynb) — CP2: 4+ моделей, feature engineering, PCA, подбор гиперпараметров, ансамбль и выбор финальной модели.
- [`report/report.md`](report/report.md) — итоговый отчет.
- [`report/report.pdf`](report/report.pdf) — PDF-версия итогового отчета.
- [`src/api.py`](src/api.py) — FastAPI для локального деплоя.
- [`app/streamlit_app.py`](app/streamlit_app.py) — Streamlit-интерфейс.

## Данные

Файлы лежат локально в `data/raw/`, но не коммитятся:

| Файл | Размер | Строки | Столбцы | Назначение |
|---|---:|---:|---:|---|
| `train.csv` | 12 MB | 61 878 | 95 | признаки + `target` |
| `test.csv` | 27 MB | 144 368 | 94 | признаки без `target` |
| `sampleSubmission.csv` | 3.3 MB | 144 368 | 10 | пример формата отправки |

Как скачать заново:

```bash
python3 -m pip install kaggle

# Один раз: принять правила соревнования на странице Kaggle и настроить токен.
# Токен берется в Kaggle Account Settings -> API.
# Legacy-вариант: положить kaggle.json в ~/.kaggle/kaggle.json

python3 -m src.download_data
```

Внутри `src.download_data` используется Kaggle CLI:

```bash
kaggle competitions download otto-group-product-classification-challenge -p data/raw
```

## Быстрый старт

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

python3 -m src.eda
python3 -m src.baseline
python3 -m src.experiments
python3 -m src.interpretability
python3 -m src.build_report_pdf

pytest
flake8 src tests
ruff check src --line-length 120
```

Notebook-запуск:

```bash
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_baseline.ipynb
jupyter notebook notebooks/03_experiments.ipynb
```

Docker:

```bash
docker compose build
docker compose run --rm ml pytest
docker compose run --rm ml python3 -m src.baseline
docker compose run --rm ml python3 -m src.experiments
```

Для Docker данные должны быть доступны в `data/raw/` на хосте или скачаны через Kaggle API.

## CP3: локальный деплой

Внешний сервер не нужен. Для проверки подготовлены FastAPI и Streamlit, которые
запускаются локально.

Сначала нужно обучить и сохранить финальную модель:

```bash
python3 -m src.experiments
```

Запуск API:

```bash
uvicorn src.api:app --reload
```

После запуска:

- Swagger UI: <http://127.0.0.1:8000/docs>
- healthcheck: <http://127.0.0.1:8000/health>

Запуск Streamlit во втором терминале:

```bash
streamlit run app/streamlit_app.py
```

Интерфейс откроется на <http://localhost:8501>.

Пример запроса к API:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"feat_1":0,"feat_2":0,"feat_3":0,"feat_4":0,"feat_5":0,"feat_6":0,"feat_7":0,"feat_8":0,"feat_9":0,"feat_10":0,"feat_11":0,"feat_12":0,"feat_13":0,"feat_14":0,"feat_15":0,"feat_16":0,"feat_17":0,"feat_18":0,"feat_19":0,"feat_20":0,"feat_21":0,"feat_22":0,"feat_23":0,"feat_24":0,"feat_25":0,"feat_26":0,"feat_27":0,"feat_28":0,"feat_29":0,"feat_30":0,"feat_31":0,"feat_32":0,"feat_33":0,"feat_34":0,"feat_35":0,"feat_36":0,"feat_37":0,"feat_38":0,"feat_39":0,"feat_40":0,"feat_41":0,"feat_42":0,"feat_43":0,"feat_44":0,"feat_45":0,"feat_46":0,"feat_47":0,"feat_48":0,"feat_49":0,"feat_50":0,"feat_51":0,"feat_52":0,"feat_53":0,"feat_54":0,"feat_55":0,"feat_56":0,"feat_57":0,"feat_58":0,"feat_59":0,"feat_60":0,"feat_61":0,"feat_62":0,"feat_63":0,"feat_64":0,"feat_65":0,"feat_66":0,"feat_67":0,"feat_68":0,"feat_69":0,"feat_70":0,"feat_71":0,"feat_72":0,"feat_73":0,"feat_74":0,"feat_75":0,"feat_76":0,"feat_77":0,"feat_78":0,"feat_79":0,"feat_80":0,"feat_81":0,"feat_82":0,"feat_83":0,"feat_84":0,"feat_85":0,"feat_86":0,"feat_87":0,"feat_88":0,"feat_89":0,"feat_90":0,"feat_91":0,"feat_92":0,"feat_93":0},"top_k":3}'
```

Docker Compose:

```bash
docker compose build
docker compose up api streamlit
```

После этого доступны:

- API: <http://localhost:8000/docs>
- UI: <http://localhost:8501>

## Результаты

Все модели обучались на stratified split 70/15/15 с `RANDOM_STATE=42`. Для сравнения моделей я смотрю в первую очередь на validation log loss.

| Модель | Feature set | Val log loss | Holdout log loss | Holdout Accuracy | Holdout Macro F1 |
|---|---|---:|---:|---:|---:|
| HistGradientBoosting | engineered | 0.4886 | 0.4911 | 0.8123 | 0.7711 |
| Soft voting top-3 | mixed | 0.5283 | 0.5302 | 0.8194 | 0.7779 |
| RandomForest tuned | engineered | 0.5882 | 0.5917 | 0.8088 | 0.7517 |
| ExtraTrees | engineered | 0.5942 | 0.6093 | 0.8112 | 0.7597 |
| LogisticRegression + log1p | log1p | 0.6182 | 0.6372 | 0.7630 | 0.6974 |
| CP1 baseline LogisticRegression | raw | 0.6290 | 0.6449 | 0.7632 | 0.6985 |
| PCA30 + LogisticRegression | raw/PCA | 0.7132 | 0.7421 | 0.7365 | 0.6322 |

Финальная модель: **HistGradientBoostingClassifier на engineered-признаках**. Она выбрана по лучшему validation log loss и стабильно подтверждается на holdout.

После запуска `python3 -m src.experiments` создаются:

- `data/processed/experiment_results.csv`
- `data/processed/experiment_summary.json`
- `data/processed/final_submission.csv`
- `models/final_model.joblib`

Эти файлы воспроизводимы и не коммитятся.

## Проверки

Перед сдачей запускались:

```bash
pytest
flake8 src tests
ruff check src --line-length 120
python3 -m src.experiments
```

## Отчет

Финальный отчет: [`report/report.md`](report/report.md)
