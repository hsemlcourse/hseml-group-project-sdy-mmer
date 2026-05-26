# Отчет по проекту

**Студент:** Щагин Дмитрий Юрьевич

**Группа:** БИВ233

## 1. Введение и постановка задачи. Обоснование метрики

Цель проекта - построить модель, которая по 93 анонимизированным числовым признакам
товара определяет одну из 9 категорий.

Это задача supervised multiclass classification. В соревновании Kaggle качество
оценивается по multiclass log loss, поэтому это главная метрика проекта. Она учитывает
не только выбранный класс, но и уверенность модели: за уверенную ошибку штраф выше.

Accuracy и macro F1 я использую как дополнительные метрики. Accuracy проще читать, а
macro F1 помогает смотреть качество при дисбалансе классов.

## 2. Поиск и описание данных

Источник данных - Kaggle competition
[Otto Group Product Classification Challenge](https://www.kaggle.com/competitions/otto-group-product-classification-challenge).
Я выбрал этот датасет, потому что он напрямую совпадает с темой проекта: нужно
классифицировать товар по числовым признакам.

Файлы данных:

| Файл | Строки | Столбцы | Описание |
|---|---:|---:|---|
| `train.csv` | 61 878 | 95 | `id`, 93 признака, `target` |
| `test.csv` | 144 368 | 94 | `id`, 93 признака |
| `sampleSubmission.csv` | 144 368 | 10 | `id` + вероятности 9 классов |

Признаки называются `feat_1` ... `feat_93`. Это неотрицательные числовые счетчики.
Целевая переменная содержит классы `Class_1` ... `Class_9`.

Данные воспроизводимо скачиваются через `src.download_data`: скрипт вызывает Kaggle CLI,
распаковывает архив в `data/raw/` и проверяет наличие трех нужных CSV-файлов.

## 3. Обработка и подготовка данных

Основной ноутбук с EDA: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb).

Проверки качества данных:

| Проверка | Результат |
|---|---:|
| Пропуски в train | 0 |
| Пропуски в test | 0 |
| Дубликаты строк в train | 0 |
| Дубликаты строк в test | 0 |
| Дубликаты `id` | 0 |
| Количество исходных признаков | 93 |
| Доля нулей в train | 79.34% |
| Доля нулей в test | 79.24% |
| Минимум/максимум признаков | 0 / 398 |

Высокие значения признаков не удалялись. По данным они похожи на большие счетчики, а не
на ошибки формата.

Для экспериментов добавлены простые агрегаты по строке:

- `row_sum` - сумма всех исходных признаков;
- `nonzero_features` - количество ненулевых признаков;
- `max_feature_value` - максимальное значение в строке;
- `mean_feature_value` - среднее значение признаков;
- `log1p`-вариант счетчиков как отдельный feature set.

Сплит: `train.csv` разбит на train/validation/holdout в пропорции 70/15/15 со
stratify по `target`. Kaggle `test.csv` не используется для оценки качества, только для
submission. Data leakage избегается через sklearn `Pipeline`: обучаемые преобразования
фитятся только на train-части.

Визуализации:

![Class distribution](images/class_distribution.png)

![Feature zero share histogram](images/feature_zero_share_hist.png)

![Class feature means heatmap](images/class_feature_means_heatmap.png)

![PCA projection](images/pca_projection.png)

## 4. Baseline-модель

Основной ноутбук с baseline: [`notebooks/02_baseline.ipynb`](../notebooks/02_baseline.ipynb).

Baseline: `StandardScaler + LogisticRegression`, без feature engineering,
`RANDOM_STATE=42`.

| Split | Log loss | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Validation | 0.6290 | 0.7662 | 0.7043 |
| Holdout | 0.6449 | 0.7632 | 0.6985 |

Эта модель нужна как честная точка отсчета: простая линейная модель на исходных 93
признаках.

## 5. Эксперименты

Основной ноутбук с экспериментами: [`notebooks/03_experiments.ipynb`](../notebooks/03_experiments.ipynb).

| Эксперимент | Гипотеза | Как проверялось | Результат |
|---|---|---|---|
| `logreg_log1p` | Логарифмирование счетчиков уменьшит влияние больших значений. | `StandardScaler + LogisticRegression` на `log1p(feat_*)`. | Val log loss `0.6182`, лучше baseline `0.6290`. |
| `logreg_engineered` | Простые агрегаты по строке добавят сигнал. | LogisticRegression на исходных + 4 агрегата. | Val log loss `0.6253`, небольшой выигрыш к baseline. |
| `pca30_logreg_raw` | 30 PCA-компонент сохранят основной сигнал и снизят шум. | `StandardScaler + PCA(30) + LogisticRegression`. | Val log loss `0.7132`, хуже baseline. |
| `multinomial_nb_raw` | Naive Bayes подойдет для неотрицательных счетчиков. | MultinomialNB на исходных признаках. | Val log loss `3.4494`, модель не подошла. |
| `complement_nb_raw` | ComplementNB будет устойчивее при дисбалансе классов. | ComplementNB на исходных признаках. | Val log loss `2.1368`, лучше MultinomialNB, но сильно хуже baseline. |
| `random_forest_engineered` | Деревья поймают нелинейные зависимости. | RandomForest на engineered-признаках. | Val log loss `0.6539`, хуже baseline. |
| `extra_trees_engineered` | Более случайный ансамбль деревьев даст лучшее обобщение. | ExtraTrees на engineered-признаках. | Val log loss `0.5942`, заметно лучше baseline. |
| `hist_gradient_boosting_engineered` | Boosting лучше работает с табличными нелинейностями. | HistGradientBoosting на engineered-признаках. | Val log loss `0.4886`, лучший результат. |
| `random_forest_tuned_engineered` | Подбор параметров улучшит RandomForest. | Изменены `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`. | Val log loss `0.5882`, лучше обычного RandomForest. |
| `extra_trees_tuned_engineered` | Подбор параметров улучшит ExtraTrees. | Изменены `n_estimators`, `min_samples_leaf`, `max_features`. | Val log loss `0.6286`, хуже обычного ExtraTrees. |
| `soft_voting_top3` | Усреднение вероятностей лучших моделей улучшит качество. | Soft voting по HistGradientBoosting, tuned RandomForest, ExtraTrees. | Val log loss `0.5283`, лучше многих моделей, но хуже HistGradientBoosting. |

Итоговая таблица:

| Модель | Feature set | Val log loss | Holdout log loss | Holdout Accuracy | Holdout Macro F1 |
|---|---|---:|---:|---:|---:|
| HistGradientBoosting | engineered | 0.4886 | 0.4911 | 0.8123 | 0.7711 |
| Soft voting top-3 | mixed | 0.5283 | 0.5302 | 0.8194 | 0.7779 |
| RandomForest tuned | engineered | 0.5882 | 0.5917 | 0.8088 | 0.7517 |
| ExtraTrees | engineered | 0.5942 | 0.6093 | 0.8112 | 0.7597 |
| LogisticRegression + log1p | log1p | 0.6182 | 0.6372 | 0.7630 | 0.6974 |
| CP1 baseline LogisticRegression | raw | 0.6290 | 0.6449 | 0.7632 | 0.6985 |
| PCA30 + LogisticRegression | raw/PCA | 0.7132 | 0.7421 | 0.7365 | 0.6322 |

![Experiment log loss](images/experiment_log_loss.png)

![Experiment accuracy and F1](images/experiment_accuracy_f1.png)

## 6. Финальная модель + интерпретируемость результатов

Финальная модель - `HistGradientBoostingClassifier` на engineered-признаках.

Почему она выбрана:

- лучший validation log loss: `0.4886`;
- holdout log loss почти такой же: `0.4911`;
- сильное улучшение относительно baseline: `0.6449` -> `0.4911` на holdout;
- soft-voting дал выше accuracy/F1, но проиграл по главной метрике log loss.

Для интерпретируемости посчитан permutation importance на holdout-сэмпле. Это не
“встроенная важность” деревьев, а проверка: насколько портится качество, если случайно
перемешать отдельный признак.

![Feature importance](images/feature_importance.png)

По важности наверху оказываются исходные счетчики и агрегаты строки. Это логично для
разреженных данных: модели полезно знать не только конкретные активные признаки, но и
общую “массу” события по товару.

## 7. Деплой

Внешний сервер не использовался, потому что по требованиям CP3 это необязательно.
Подготовлен локальный деплой:

- FastAPI для программных запросов к модели;
- Streamlit для ручной проверки через интерфейс;
- Docker Compose для воспроизводимого запуска.

Команды запуска:

```bash
python3 -m src.experiments
uvicorn src.api:app --reload
streamlit run app/streamlit_app.py
```

Через Docker:

```bash
docker compose build
docker compose up api streamlit
```

Адреса:

- FastAPI docs: `http://127.0.0.1:8000/docs`;
- Streamlit UI: `http://localhost:8501`.

API:

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/health` | Проверка статуса и наличия модели |
| `GET` | `/features` | Список ожидаемых признаков |
| `POST` | `/predict` | Предсказание для одного товара |
| `POST` | `/predict_batch` | Предсказание для нескольких товаров |

Скриншоты деплоя:

![FastAPI docs](images/deploy_fastapi_docs.png)

![Streamlit prediction](images/deploy_streamlit_prediction.png)

Видео работы: [Google Drive](https://drive.google.com/file/d/1c38T8wcR-VIvTRWXV-ibWE2ZgN5Ud88X/view?usp=sharing)

## 8. Заключение и выводы

В проекте получился полный путь от данных до локального сервиса:

- данные загружаются и проверяются воспроизводимо;
- есть EDA, baseline и эксперименты с несколькими семействами моделей;
- лучшая модель выбрана по основной метрике Kaggle - multiclass log loss;
- добавлена интерпретируемость через permutation importance;
- модель доступна через FastAPI и простой Streamlit-интерфейс;
- отчет собирается в PDF.

Главный результат: финальная HistGradientBoosting-модель снизила holdout log loss с
`0.6449` у baseline до `0.4911`.
