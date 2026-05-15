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
│   ├── config.py               # Пути и random seed
│   ├── data.py                 # Загрузка, валидация, summary
│   ├── download_data.py        # Загрузка и распаковка данных через Kaggle CLI
│   ├── eda.py                  # Первичные визуализации
│   └── experiments.py          # CP2-эксперименты и финальная модель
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
