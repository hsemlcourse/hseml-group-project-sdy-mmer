"""Model experiments for CP2."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.baseline import make_train_val_test_split
from src.config import (
    CLASS_LABELS,
    ID_COLUMN,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.data import get_feature_columns, load_raw_data, validate_otto_data


@dataclass(frozen=True)
class ExperimentSpec:
    """A model experiment description."""

    name: str
    model: object
    feature_set: str
    comment: str


def add_engineered_features(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Add simple aggregate features for sparse count data."""

    result = frame[feature_columns].copy()
    result["row_sum"] = result.sum(axis=1)
    result["nonzero_features"] = (result[feature_columns] > 0).sum(axis=1)
    result["max_feature_value"] = result[feature_columns].max(axis=1)
    result["mean_feature_value"] = result[feature_columns].mean(axis=1)
    return result


def make_features(
    frame: pd.DataFrame,
    feature_columns: list[str],
    feature_set: str,
) -> pd.DataFrame:
    """Build a feature matrix by feature set name."""

    if feature_set == "raw":
        return frame[feature_columns].copy()
    if feature_set == "engineered":
        return add_engineered_features(frame, feature_columns)
    if feature_set == "log1p":
        return np.log1p(frame[feature_columns]).copy()
    raise ValueError(f"Unknown feature set: {feature_set}")


def build_experiment_specs(seed: int = RANDOM_STATE) -> list[ExperimentSpec]:
    """Create the CP2 model experiment grid."""

    return [
        ExperimentSpec(
            name="baseline_logreg_raw",
            model=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(max_iter=1000, random_state=seed, solver="lbfgs"),
                    ),
                ]
            ),
            feature_set="raw",
            comment="CP1 baseline: linear model on original features.",
        ),
        ExperimentSpec(
            name="logreg_log1p",
            model=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(max_iter=1000, random_state=seed, solver="lbfgs"),
                    ),
                ]
            ),
            feature_set="log1p",
            comment="Log transform reduces the effect of large count values.",
        ),
        ExperimentSpec(
            name="logreg_engineered",
            model=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(max_iter=1000, random_state=seed, solver="lbfgs"),
                    ),
                ]
            ),
            feature_set="engineered",
            comment="Baseline model with aggregate count features.",
        ),
        ExperimentSpec(
            name="pca30_logreg_raw",
            model=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("pca", PCA(n_components=30, random_state=seed)),
                    (
                        "model",
                        LogisticRegression(max_iter=1000, random_state=seed, solver="lbfgs"),
                    ),
                ]
            ),
            feature_set="raw",
            comment="Dimensionality reduction experiment: 93 -> 30 PCA components.",
        ),
        ExperimentSpec(
            name="multinomial_nb_raw",
            model=MultinomialNB(alpha=0.5),
            feature_set="raw",
            comment="Naive Bayes for non-negative sparse count features.",
        ),
        ExperimentSpec(
            name="complement_nb_raw",
            model=ComplementNB(alpha=0.5),
            feature_set="raw",
            comment="Naive Bayes variant often more stable for imbalanced classes.",
        ),
        ExperimentSpec(
            name="random_forest_engineered",
            model=RandomForestClassifier(
                n_estimators=120,
                max_depth=22,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=seed,
            ),
            feature_set="engineered",
            comment="Bagging tree ensemble with aggregate features.",
        ),
        ExperimentSpec(
            name="extra_trees_engineered",
            model=ExtraTreesClassifier(
                n_estimators=160,
                max_depth=None,
                min_samples_leaf=1,
                n_jobs=-1,
                random_state=seed,
            ),
            feature_set="engineered",
            comment="More randomized tree ensemble; expected strong tabular baseline.",
        ),
        ExperimentSpec(
            name="hist_gradient_boosting_engineered",
            model=HistGradientBoostingClassifier(
                max_iter=140,
                learning_rate=0.08,
                l2_regularization=0.1,
                random_state=seed,
            ),
            feature_set="engineered",
            comment="Boosting model with shallow additive trees.",
        ),
        ExperimentSpec(
            name="extra_trees_tuned_engineered",
            model=ExtraTreesClassifier(
                n_estimators=220,
                max_depth=None,
                min_samples_leaf=2,
                max_features="sqrt",
                n_jobs=-1,
                random_state=seed,
            ),
            feature_set="engineered",
            comment="Manual hyperparameter tuning for ExtraTrees.",
        ),
        ExperimentSpec(
            name="random_forest_tuned_engineered",
            model=RandomForestClassifier(
                n_estimators=180,
                max_depth=None,
                min_samples_leaf=1,
                max_features="sqrt",
                n_jobs=-1,
                random_state=seed,
            ),
            feature_set="engineered",
            comment="Manual hyperparameter tuning for RandomForest.",
        ),
    ]


def predict_probabilities(model: object, features: pd.DataFrame) -> np.ndarray:
    """Predict probabilities while silencing benign floating point warnings."""

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return model.predict_proba(features)


def get_model_classes(model: object) -> list[str]:
    """Return class labels from either a plain estimator or a Pipeline."""

    if hasattr(model, "classes_"):
        return list(model.classes_)
    return list(model.named_steps["model"].classes_)


def fit_experiment(
    spec: ExperimentSpec,
    train_part: pd.DataFrame,
    validation_part: pd.DataFrame,
    holdout_part: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[object, dict[str, object]]:
    """Fit one experiment and return fitted model plus metrics."""

    X_train = make_features(train_part, feature_columns, spec.feature_set)
    y_train = train_part[TARGET_COLUMN]
    X_validation = make_features(validation_part, feature_columns, spec.feature_set)
    X_holdout = make_features(holdout_part, feature_columns, spec.feature_set)

    fitted_model = clone(spec.model)
    started_at = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        fitted_model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started_at

    validation_probabilities = predict_probabilities(fitted_model, X_validation)
    holdout_probabilities = predict_probabilities(fitted_model, X_holdout)
    validation_predictions = fitted_model.predict(X_validation)
    holdout_predictions = fitted_model.predict(X_holdout)
    class_order = get_model_classes(fitted_model)

    metrics = {
        "model": spec.name,
        "feature_set": spec.feature_set,
        "comment": spec.comment,
        "fit_seconds": round(fit_seconds, 3),
        "validation_log_loss": float(
            log_loss(validation_part[TARGET_COLUMN], validation_probabilities, labels=class_order)
        ),
        "validation_accuracy": float(
            accuracy_score(validation_part[TARGET_COLUMN], validation_predictions)
        ),
        "validation_macro_f1": float(
            f1_score(
                validation_part[TARGET_COLUMN],
                validation_predictions,
                average="macro",
            )
        ),
        "holdout_log_loss": float(
            log_loss(holdout_part[TARGET_COLUMN], holdout_probabilities, labels=class_order)
        ),
        "holdout_accuracy": float(accuracy_score(holdout_part[TARGET_COLUMN], holdout_predictions)),
        "holdout_macro_f1": float(
            f1_score(holdout_part[TARGET_COLUMN], holdout_predictions, average="macro")
        ),
    }
    return fitted_model, metrics


def evaluate_probability_ensemble(
    fitted_models: dict[str, object],
    specs: dict[str, ExperimentSpec],
    validation_part: pd.DataFrame,
    holdout_part: pd.DataFrame,
    feature_columns: list[str],
    model_names: list[str],
) -> dict[str, object]:
    """Evaluate a soft-voting ensemble by averaging class probabilities."""

    validation_probabilities = []
    holdout_probabilities = []
    for model_name in model_names:
        model = fitted_models[model_name]
        feature_set = specs[model_name].feature_set
        validation_probabilities.append(
            predict_probabilities(
                model,
                make_features(validation_part, feature_columns, feature_set),
            )
        )
        holdout_probabilities.append(
            predict_probabilities(model, make_features(holdout_part, feature_columns, feature_set))
        )

    validation_mean = np.mean(validation_probabilities, axis=0)
    holdout_mean = np.mean(holdout_probabilities, axis=0)
    validation_predictions = np.array(CLASS_LABELS)[np.argmax(validation_mean, axis=1)]
    holdout_predictions = np.array(CLASS_LABELS)[np.argmax(holdout_mean, axis=1)]

    return {
        "model": "soft_voting_top3",
        "feature_set": "mixed",
        "comment": f"Average probabilities from: {', '.join(model_names)}.",
        "fit_seconds": 0.0,
        "validation_log_loss": float(
            log_loss(validation_part[TARGET_COLUMN], validation_mean, labels=CLASS_LABELS)
        ),
        "validation_accuracy": float(
            accuracy_score(validation_part[TARGET_COLUMN], validation_predictions)
        ),
        "validation_macro_f1": float(
            f1_score(
                validation_part[TARGET_COLUMN],
                validation_predictions,
                average="macro",
            )
        ),
        "holdout_log_loss": float(
            log_loss(holdout_part[TARGET_COLUMN], holdout_mean, labels=CLASS_LABELS)
        ),
        "holdout_accuracy": float(accuracy_score(holdout_part[TARGET_COLUMN], holdout_predictions)),
        "holdout_macro_f1": float(
            f1_score(holdout_part[TARGET_COLUMN], holdout_predictions, average="macro")
        ),
    }


def build_submission_for_model(
    model: object,
    test: pd.DataFrame,
    feature_columns: list[str],
    feature_set: str,
) -> pd.DataFrame:
    """Build a submission from a fitted final model."""

    probabilities = predict_probabilities(model, make_features(test, feature_columns, feature_set))
    submission = pd.DataFrame(probabilities, columns=get_model_classes(model))
    submission = submission.reindex(columns=CLASS_LABELS)
    submission.insert(0, ID_COLUMN, test[ID_COLUMN].to_numpy())
    return submission


def run_experiments(seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Run CP2 experiments and save metrics/artifacts."""

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_raw_data()
    validate_otto_data(data)
    feature_columns = get_feature_columns(data.train)
    train_part, validation_part, holdout_part = make_train_val_test_split(data.train, seed=seed)

    specs = build_experiment_specs(seed)
    fitted_models: dict[str, object] = {}
    metrics: list[dict[str, object]] = []
    spec_by_name = {spec.name: spec for spec in specs}

    for spec in specs:
        model, model_metrics = fit_experiment(
            spec,
            train_part,
            validation_part,
            holdout_part,
            feature_columns,
        )
        fitted_models[spec.name] = model
        metrics.append(model_metrics)
        print(f"{spec.name}: validation_log_loss={model_metrics['validation_log_loss']:.4f}")

    metrics_frame = pd.DataFrame(metrics).sort_values("validation_log_loss").reset_index(drop=True)
    ensemble_members = metrics_frame.head(3)["model"].tolist()
    ensemble_metrics = evaluate_probability_ensemble(
        fitted_models,
        spec_by_name,
        validation_part,
        holdout_part,
        feature_columns,
        ensemble_members,
    )
    metrics_frame = pd.concat(
        [metrics_frame, pd.DataFrame([ensemble_metrics])],
        ignore_index=True,
    ).sort_values("validation_log_loss").reset_index(drop=True)

    best_row = metrics_frame.iloc[0].to_dict()
    if best_row["model"] == "soft_voting_top3":
        final_model_name = ensemble_members[0]
    else:
        final_model_name = best_row["model"]
    final_spec = spec_by_name[final_model_name]
    final_model = clone(final_spec.model)
    final_features = make_features(data.train, feature_columns, final_spec.feature_set)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        final_model.fit(final_features, data.train[TARGET_COLUMN])

    submission = build_submission_for_model(
        final_model,
        data.test,
        feature_columns,
        final_spec.feature_set,
    )
    metrics_frame.to_csv(PROCESSED_DATA_DIR / "experiment_results.csv", index=False)
    submission.to_csv(PROCESSED_DATA_DIR / "final_submission.csv", index=False)
    joblib.dump(final_model, MODELS_DIR / "final_model.joblib")
    with (PROCESSED_DATA_DIR / "experiment_summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "seed": seed,
                "best_by_validation_log_loss": best_row,
                "final_saved_model": final_model_name,
                "ensemble_members": ensemble_members,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    return metrics_frame


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""

    args = parse_args()
    results = run_experiments(seed=args.seed)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
