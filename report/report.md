# Отчет по проекту

**Студент:** Щагин Дмитрий Юрьевич
**Группа:** БИВ233

## 1. Введение и постановка задачи

Цель проекта - построить модель, которая по 93 анонимизированным числовым признакам продукта определяет одну из 9 товарных категорий.

Тип задачи - supervised multiclass classification. Практический смысл задачи: автоматическая классификация помогает поддерживать консистентную аналитику товарного ассортимента в e-commerce.

Основная метрика - multiclass log loss, потому что в соревновании требуется предсказывать вероятности принадлежности к каждому классу. Accuracy и macro F1 считаются дополнительно: accuracy проще интерпретировать, macro F1 полезна при дисбалансе классов. При выборе финальной модели приоритет отдается log loss.

## 2. Поиск и описание данных

Источник данных - Kaggle competition [Otto Group Product Classification Challenge](https://www.kaggle.com/competitions/otto-group-product-classification-challenge). Я выбрал этот датасет, потому что он напрямую совпадает с темой проекта: нужно классифицировать товар по числовым признакам. При этом данные достаточно большие для экспериментов, но их можно спокойно обрабатывать локально.

Файлы данных:

| Файл | Строки | Столбцы | Описание |
|---|---:|---:|---|
| `train.csv` | 61 878 | 95 | `id`, 93 признака, `target` |
| `test.csv` | 144 368 | 94 | `id`, 93 признака |
| `sampleSubmission.csv` | 144 368 | 10 | `id` + вероятности 9 классов |

Признаки называются `feat_1` ... `feat_93`. Это неотрицательные числовые счетчики анонимизированных событий. Целевая переменная содержит 9 классов: `Class_1` ... `Class_9`.

Данные можно воспроизвести через `src.download_data`: скрипт скачивает архив через Kaggle CLI, распаковывает его в `data/raw/` и проверяет наличие `train.csv`, `test.csv`, `sampleSubmission.csv`.

## 3. Обработка и подготовка данных

Основной ноутбук с EDA и подготовкой данных: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb).

Проверки очистки:

| Проверка | Результат |
|---|---:|
| Пропуски в train | 0 |
| Пропуски в test | 0 |
| Дубликаты строк в train | 0 |
| Дубликаты строк в test | 0 |
| Дубликаты `id` в train/test | 0 |
| Количество исходных признаков | 93 |
| Доля нулей в train | 79.34% |
| Доля нулей в test | 79.24% |
| Минимум/максимум признаков | 0 / 398 |

Для анализа и CP2-моделей были добавлены engineered-признаки:

- `row_sum` - сумма значений всех исходных признаков;
- `nonzero_features` - количество ненулевых признаков;
- `max_feature_value` - максимальное значение признака в строке;
- `mean_feature_value` - среднее значение признаков;
- `log1p`-вариант исходных счетчиков как отдельный feature set.

Высокие значения признаков не удалялись: они выглядят как естественные большие счетчики, а не ошибки формата.

Визуализации:

![Class distribution](images/class_distribution.png)

![Feature zero share histogram](images/feature_zero_share_hist.png)

![Class feature means heatmap](images/class_feature_means_heatmap.png)

![Row aggregates by class](images/row_aggregates_by_class.png)

![PCA projection](images/pca_projection.png)

Сплит: исходный `train.csv` разбит на train/validation/holdout в пропорции 70/15/15 со stratify по `target`. Kaggle `test.csv` не используется для оценки качества, только для формирования submission. Data leakage избегается за счет sklearn `Pipeline` и применения всех обучаемых преобразований только на train-части.

## 4. Baseline-модель

Основной ноутбук с baseline: [`notebooks/02_baseline.ipynb`](../notebooks/02_baseline.ipynb).

Baseline: `StandardScaler + LogisticRegression`, без feature engineering, `RANDOM_STATE=42`.

| Split | Log loss | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Validation | 0.6290 | 0.7662 | 0.7043 |
| Holdout | 0.6449 | 0.7632 | 0.6985 |

Baseline используется как точка отсчета для CP2-экспериментов.

## 5. CP2: эксперименты

Основной ноутбук с экспериментами: [`notebooks/03_experiments.ipynb`](../notebooks/03_experiments.ipynb).

Были проверены разные семейства моделей:

- LogisticRegression на исходных признаках;
- LogisticRegression на `log1p`-признаках;
- LogisticRegression с engineered-признаками;
- PCA30 + LogisticRegression;
- MultinomialNB;
- ComplementNB;
- RandomForest;
- ExtraTrees;
- HistGradientBoosting;
- tuned RandomForest;
- tuned ExtraTrees;
- soft-voting ensemble по вероятностям трех лучших моделей.

Таблица результатов:

| Модель | Feature set | Val log loss | Holdout log loss | Holdout Accuracy | Holdout Macro F1 |
|---|---|---:|---:|---:|---:|
| HistGradientBoosting | engineered | 0.4886 | 0.4911 | 0.8123 | 0.7711 |
| Soft voting top-3 | mixed | 0.5283 | 0.5302 | 0.8194 | 0.7779 |
| RandomForest tuned | engineered | 0.5882 | 0.5917 | 0.8088 | 0.7517 |
| ExtraTrees | engineered | 0.5942 | 0.6093 | 0.8112 | 0.7597 |
| LogisticRegression + log1p | log1p | 0.6182 | 0.6372 | 0.7630 | 0.6974 |
| LogisticRegression + engineered | engineered | 0.6253 | 0.6414 | 0.7647 | 0.7000 |
| ExtraTrees tuned | engineered | 0.6286 | 0.6269 | 0.8013 | 0.7341 |
| CP1 baseline LogisticRegression | raw | 0.6290 | 0.6449 | 0.7632 | 0.6985 |
| RandomForest | engineered | 0.6539 | 0.6552 | 0.7874 | 0.7135 |
| PCA30 + LogisticRegression | raw/PCA | 0.7132 | 0.7421 | 0.7365 | 0.6322 |
| ComplementNB | raw | 2.1368 | 2.1967 | 0.7062 | 0.5275 |
| MultinomialNB | raw | 3.4494 | 3.5706 | 0.6686 | 0.6286 |

Графики результатов:

![Experiment log loss](images/experiment_log_loss.png)

![Experiment accuracy and F1](images/experiment_accuracy_f1.png)

## 6. Подбор гиперпараметров

В CP2 использован компактный ручной перебор гиперпараметров, чтобы эксперимент оставался воспроизводимым:

- RandomForest: менялись `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`;
- ExtraTrees: менялись `n_estimators`, `min_samples_leaf`, `max_features`;
- PCA + LogisticRegression: проверено уменьшение размерности до 30 компонент.

Tuned RandomForest заметно улучшил обычный RandomForest по log loss: validation log loss снизился с `0.6539` до `0.5882`. Для ExtraTrees tuned-вариант оказался хуже базового ExtraTrees по validation log loss, поэтому он не выбран.

## 7. Уменьшение размерности

Так как исходных признаков 93, был проведен эксперимент `PCA30 + LogisticRegression`. Он ухудшил качество относительно baseline: validation log loss `0.7132` против `0.6290`. Значит, первые 30 PCA-компонент теряют полезную информацию для классификации, и финальная модель должна работать с исходными/engineered признаками.

![PCA explained variance](images/pca_explained_variance.png)

## 8. Ансамбль

Soft-voting ensemble усредняет вероятности трех лучших моделей:

- HistGradientBoosting;
- tuned RandomForest;
- ExtraTrees.

Ансамбль улучшил holdout accuracy и macro F1, но проиграл лучшей одиночной модели по главной метрике log loss:

| Модель | Val log loss | Holdout log loss | Holdout Accuracy | Holdout Macro F1 |
|---|---:|---:|---:|---:|
| HistGradientBoosting | 0.4886 | 0.4911 | 0.8123 | 0.7711 |
| Soft voting top-3 | 0.5283 | 0.5302 | 0.8194 | 0.7779 |

Поэтому ансамбль оставлен как полезный эксперимент, но не выбран финальной моделью.

## 9. Финальная модель и выводы

Финальная модель - `HistGradientBoostingClassifier` на engineered-признаках.

Причины выбора:

- лучший validation log loss среди всех экспериментов: `0.4886`;
- стабильный holdout log loss: `0.4911`;
- заметное улучшение относительно baseline: holdout log loss снизился с `0.6449` до `0.4911`;
- модель улавливает нелинейные зависимости между разреженными счетчиками и классами;
- PCA и Naive Bayes показали худшее качество, а ансамбль уступил по главной метрике log loss.

Итог: на CP2 лучше всего сработала boosting-модель с простыми агрегированными признаками.

## 10. Воспроизводимость

В проекте есть:

- фиксированный `RANDOM_STATE=42`;
- `requirements.txt`;
- линтеры `flake8` и `ruff`;
- тесты `pytest`;
- Dockerfile и `docker-compose.yml`;
- модули в `src/`;
- выполненные notebooks с outputs.

Основные команды:

```bash
python3 -m src.download_data
python3 -m src.eda
python3 -m src.baseline
python3 -m src.experiments
pytest
flake8 src tests
ruff check src --line-length 120
```

Docker:

```bash
docker compose build
docker compose run --rm ml pytest
docker compose run --rm ml python3 -m src.experiments
```
