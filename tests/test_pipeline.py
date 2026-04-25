import pandas as pd
from sklearn.pipeline import Pipeline

from src.baseline import build_baseline_pipeline, make_train_val_test_split
from src.data import OttoData, get_feature_columns, validate_otto_data


def _small_otto_data() -> OttoData:
    labels = [f"Class_{index}" for index in range(1, 10)] * 4
    train = pd.DataFrame(
        {
            "id": range(1, len(labels) + 1),
            "feat_2": [index % 4 for index in range(len(labels))],
            "feat_1": [(index + 1) % 4 for index in range(len(labels))],
            "target": labels,
        }
    )
    test = train.drop(columns=["target"]).copy()
    sample_submission = pd.DataFrame({"id": test["id"]})
    for index in range(1, 10):
        sample_submission[f"Class_{index}"] = 0
    return OttoData(train=train, test=test, sample_submission=sample_submission)


def test_feature_columns_are_sorted_by_suffix() -> None:
    data = _small_otto_data()

    assert get_feature_columns(data.train) == ["feat_1", "feat_2"]


def test_validate_otto_data_accepts_expected_schema() -> None:
    data = _small_otto_data()

    validate_otto_data(data)


def test_baseline_pipeline_is_sklearn_pipeline() -> None:
    pipeline = build_baseline_pipeline(seed=42)

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["scaler", "model"]


def test_split_preserves_rows_and_class_coverage() -> None:
    data = _small_otto_data()

    train, validation, holdout = make_train_val_test_split(
        data.train,
        seed=42,
        val_size=0.25,
        test_size=0.25,
    )

    assert len(train) + len(validation) + len(holdout) == len(data.train)
    assert set(train["target"]) == set(data.train["target"])
