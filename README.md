# ML Project - Otto Group Product Classification

**Студент:** Щагин Дмитрий Юрьевич

**Группа:** БИВ233

## Описание задачи

**Задача:** многоклассовая классификация товарной категории по анонимизированным числовым признакам продукта.

**Датасет:** [Otto Group Product Classification Challenge](https://www.kaggle.com/competitions/otto-group-product-classification-challenge).

**Целевая метрика:** multiclass log loss. Это основная метрика соревнования: модель должна выдавать вероятности для 9 классов, а не только номер класса. Дополнительно считаются accuracy и macro F1 для более понятной интерпретации качества.

## Структура репозитория

```text
.
├── data
│   ├── raw                     # Исходные Kaggle CSV, не коммитятся
│   └── processed               # Метрики, summary и submission, не коммитятся
├── models                      # Сохраненные модели, не коммитятся
├── notebooks
│   ├── 01_eda.ipynb            # EDA, очистка, визуализации, выводы
│   └── 02_baseline.ipynb       # Baseline-модель без feature engineering
├── presentation                # Материалы для защиты
├── report
│   ├── images                  # EDA-графики
│   └── report.md               # Отчет по проекту
├── src
│   ├── baseline.py             # Baseline-модель
│   ├── config.py               # Пути и random seed
│   ├── data.py                 # Загрузка, валидация, summary
│   └── eda.py                  # Первичные визуализации
├── tests
│   └── test_pipeline.py        # Тесты базовой логики
├── requirements.txt
└── README.md
```

Главные артефакты CP1:

- [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) — анализ датасета, проверка пропусков, дублей, типов, выбросов, визуализации и выводы.
- [`notebooks/02_baseline.ipynb`](notebooks/02_baseline.ipynb) — подготовка split, обучение baseline-модели, метрики и сохранение submission.

Папка `src/` оставлена как вспомогательная воспроизводимая кодовая база: те же базовые операции вынесены в модули и покрыты тестами.

## Данные

Файлы лежат локально в `data/raw/`:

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

kaggle competitions files otto-group-product-classification-challenge
kaggle competitions download otto-group-product-classification-challenge -p data/raw
unzip data/raw/otto-group-product-classification-challenge.zip -d data/raw
```

Команды `files` и `download` описаны в официальной документации [Kaggle CLI competitions](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md).

## Быстрый старт

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

# Основные CP1 notebooks можно открыть и выполнить в Jupyter/VS Code:
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_baseline.ipynb

# Скриптовый запуск той же логики:
python3 -m src.eda
python3 -m src.baseline
pytest
flake8 src tests
```

После запуска baseline создаются:

- `data/processed/dataset_summary.json`
- `data/processed/baseline_metrics.json`
- `data/processed/baseline_submission.csv`
- `models/baseline_logreg.joblib`
- графики в `report/images/`

## Текущий результат CP1

Baseline без feature engineering: `StandardScaler + LogisticRegression`, stratified split 70/15/15, `RANDOM_STATE=42`.

| Split | Log loss | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Validation | 0.6290 | 0.7662 | 0.7043 |
| Holdout | 0.6449 | 0.7632 | 0.6985 |


## Отчет

Финальный отчет: [`report/report.md`](report/report.md)
