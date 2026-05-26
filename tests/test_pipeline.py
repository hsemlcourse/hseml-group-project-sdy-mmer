import pandas as pd
from sklearn.pipeline import Pipeline

from src.baseline import build_baseline_pipeline, make_train_val_test_split
from src.data import OttoData, get_feature_columns, validate_otto_data
from src.download_data import EXPECTED_FILES
from src.experiments import add_engineered_features, build_experiment_specs, make_features
from src.prediction import EXPECTED_FEATURES, payloads_to_frame, validate_feature_payload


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


def test_engineered_features_are_added() -> None:
    data = _small_otto_data()
    feature_columns = get_feature_columns(data.train)

    engineered = add_engineered_features(data.train, feature_columns)

    assert list(engineered.columns) == [
        "feat_1",
        "feat_2",
        "row_sum",
        "nonzero_features",
        "max_feature_value",
        "mean_feature_value",
    ]
    assert engineered["row_sum"].iloc[0] == 1
    assert engineered["nonzero_features"].iloc[0] == 1


def test_feature_variants_have_expected_shapes() -> None:
    data = _small_otto_data()
    feature_columns = get_feature_columns(data.train)

    raw = make_features(data.train, feature_columns, "raw")
    engineered = make_features(data.train, feature_columns, "engineered")
    log1p = make_features(data.train, feature_columns, "log1p")

    assert raw.shape[1] == 2
    assert engineered.shape[1] == 6
    assert log1p.shape == raw.shape


def test_cp2_experiment_specs_cover_required_models() -> None:
    model_names = [spec.name for spec in build_experiment_specs(seed=42)]

    assert "baseline_logreg_raw" in model_names
    assert "pca30_logreg_raw" in model_names
    assert "random_forest_engineered" in model_names
    assert "extra_trees_engineered" in model_names
    assert "hist_gradient_boosting_engineered" in model_names
    assert len(model_names) >= 5


def test_download_script_documents_expected_kaggle_files() -> None:
    assert EXPECTED_FILES == ("train.csv", "test.csv", "sampleSubmission.csv")


def test_prediction_payload_validation_accepts_expected_features() -> None:
    payload = {feature: 0 for feature in EXPECTED_FEATURES}

    validated = validate_feature_payload(payload)

    assert list(validated) == list(EXPECTED_FEATURES)
    assert all(value == 0 for value in validated.values())


def test_prediction_payload_validation_rejects_missing_feature() -> None:
    payload = {feature: 0 for feature in EXPECTED_FEATURES}
    payload.pop("feat_93")

    try:
        validate_feature_payload(payload)
    except ValueError as exc:
        assert "Missing required features" in str(exc)
    else:
        raise AssertionError("Missing feature was not rejected.")


def test_prediction_frame_preserves_feature_order() -> None:
    payload = {feature: index for index, feature in enumerate(EXPECTED_FEATURES)}

    frame = payloads_to_frame([payload])

    assert list(frame.columns) == list(EXPECTED_FEATURES)
    assert frame.shape == (1, 93)
