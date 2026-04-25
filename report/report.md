# Отчет по проекту

**Студент:** Щагин Дмитрий Юрьевич
**Группа:** БИВ233

## 1. Введение и постановка задачи

Цель проекта - построить модель, которая по 93 анонимизированным числовым признакам продукта определяет одну из 9 товарных категорий.

Тип задачи - supervised multiclass classification. Практический смысл задачи: одинаковые или похожие продукты в большой e-commerce инфраструктуре могут попадать в разные внутренние категории, поэтому автоматическая классификация помогает поддерживать консистентную аналитику товарного ассортимента.

Основная метрика - multiclass log loss, потому что в соревновании требуется предсказывать вероятности принадлежности к каждому классу. Accuracy и macro F1 считаются дополнительно: accuracy проще интерпретировать, macro F1 полезна при дисбалансе классов.

## 2. Поиск и описание данных

Источник данных - Kaggle competition [Otto Group Product Classification Challenge](https://www.kaggle.com/competitions/otto-group-product-classification-challenge). Датасет выбран потому, что он напрямую соответствует задаче классификации товарной категории, имеет реальные e-commerce данные и при этом достаточно мал для локальных экспериментов.

Файлы данных:

| Файл | Строки | Столбцы | Описание |
|---|---:|---:|---|
| `train.csv` | 61 878 | 95 | `id`, 93 признака, `target` |
| `test.csv` | 144 368 | 94 | `id`, 93 признака |
| `sampleSubmission.csv` | 144 368 | 10 | `id` + вероятности 9 классов |

Признаки называются `feat_1` ... `feat_93`. Это неотрицательные числовые счетчики анонимизированных событий. Целевая переменная содержит 9 классов: `Class_1` ... `Class_9`.

Распределение классов в train:

| Класс | Количество |
|---|---:|
| Class_1 | 1 929 |
| Class_2 | 16 122 |
| Class_3 | 8 004 |
| Class_4 | 2 691 |
| Class_5 | 2 739 |
| Class_6 | 14 135 |
| Class_7 | 2 839 |
| Class_8 | 8 464 |
| Class_9 | 4 955 |

## 3. Обработка и подготовка данных

Основной notebook с EDA и подготовкой данных: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb).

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

Feature engineering в CP1 не применяется: baseline обучается только на исходных 93 признаках. Это сделано специально, чтобы получить честную начальную точку сравнения.

Визуализации:

![Class distribution](images/class_distribution.png)

![Feature zero share histogram](images/feature_zero_share_hist.png)

![Class feature means heatmap](images/class_feature_means_heatmap.png)

![Row aggregates by class](images/row_aggregates_by_class.png)

![PCA projection](images/pca_projection.png)

Сплит: исходный `train.csv` разбит на train/validation/holdout в пропорции 70/15/15 со stratify по `target`. Kaggle `test.csv` не используется для оценки качества, только для формирования submission. Data leakage избегается за счет sklearn `Pipeline`: scaler обучается только на train-части внутри fit.

## 4. Baseline-модель

Основной notebook с обучением модели: [`notebooks/02_baseline.ipynb`](../notebooks/02_baseline.ipynb).

Baseline: `StandardScaler + LogisticRegression`, без feature engineering, `RANDOM_STATE=42`.

| Split | Log loss | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Validation | 0.6290 | 0.7662 | 0.7043 |
| Holdout | 0.6449 | 0.7632 | 0.6985 |

Модель сохранена в `models/baseline_logreg.joblib`, submission - в `data/processed/baseline_submission.csv`.

## 5. Следующие эксперименты

Для полного проекта нужно расширить modeling-блок:

- добавить минимум 4-5 моделей: RandomForest, ExtraTrees, GradientBoosting/HistGradientBoosting, XGBoost или LightGBM, KNN/Naive Bayes;
- провести подбор гиперпараметров;
- сравнить модели в единой таблице экспериментов;
- попробовать PCA или другой метод уменьшения размерности и визуализировать классы;
- собрать простой ансамбль по вероятностям.

## 6. Воспроизводимость

В проекте есть фиксированный seed, `requirements.txt`, тесты и линтеры. Основные команды:

```bash
python3 -m src.eda
python3 -m src.baseline
pytest
flake8 src tests
```

Для CP1 главными проверяемыми артефактами являются два выполненных notebook-файла:

- `notebooks/01_eda.ipynb`
- `notebooks/02_baseline.ipynb`
