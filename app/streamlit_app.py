"""Streamlit UI for the CP3 local deployment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "test.csv"
FEATURES = [f"feat_{index}" for index in range(1, 94)]


def load_test_examples() -> pd.DataFrame | None:
    """Load local Kaggle test examples if the CSV exists."""

    if not TEST_DATA_PATH.exists():
        return None
    return pd.read_csv(TEST_DATA_PATH, nrows=500)


def request_prediction(api_url: str, features: dict[str, Any]) -> dict[str, Any]:
    """Send one prediction request to FastAPI."""

    response = requests.post(
        f"{api_url.rstrip('/')}/predict",
        json={"features": features, "top_k": 5},
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


st.set_page_config(
    page_title="Otto Product Classifier",
    layout="wide",
)

st.title("Otto Product Classifier")
st.caption("Local CP3 demo: Streamlit interface sends requests to FastAPI.")

api_url = st.sidebar.text_input("FastAPI URL", value="http://localhost:8000")
mode = st.sidebar.radio("Input mode", ["Example from test.csv", "Upload CSV", "Manual row"])
auto_predict = st.sidebar.checkbox("Auto predict current row", value=True)

examples = load_test_examples()
row = pd.DataFrame([{feature: 0.0 for feature in FEATURES}])

if mode == "Example from test.csv":
    if examples is None:
        st.warning("data/raw/test.csv was not found. Use manual input or upload a CSV.")
    else:
        max_index = len(examples) - 1
        selected_index = st.sidebar.number_input(
            "Example row",
            min_value=0,
            max_value=max_index,
            value=0,
            step=1,
        )
        row = examples.loc[[selected_index], FEATURES].reset_index(drop=True)

elif mode == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV with feat_1 ... feat_93 columns")
    if uploaded_file is not None:
        uploaded = pd.read_csv(uploaded_file)
        missing = [feature for feature in FEATURES if feature not in uploaded.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing[:8])}")
        else:
            row_number = st.number_input(
                "Row to predict",
                min_value=0,
                max_value=len(uploaded) - 1,
                value=0,
                step=1,
            )
            row = uploaded.loc[[row_number], FEATURES].reset_index(drop=True)

else:
    st.write("Edit feature values in the table below.")

edited_row = st.data_editor(
    row.astype(float),
    hide_index=True,
    use_container_width=True,
    num_rows="fixed",
)

left, right = st.columns([1, 2])
with left:
    predict_button = st.button("Predict", type="primary", use_container_width=True)

if predict_button or auto_predict:
    payload = edited_row.iloc[0][FEATURES].to_dict()
    try:
        prediction = request_prediction(api_url, payload)
    except requests.RequestException as exc:
        st.error(f"Request failed: {exc}")
    else:
        probabilities = pd.DataFrame(
            [
                {"class": label, "probability": probability}
                for label, probability in prediction["probabilities"].items()
            ]
        ).sort_values("probability", ascending=False)

        with left:
            st.metric("Predicted class", prediction["predicted_class"])
            st.write("Top classes")
            st.dataframe(pd.DataFrame(prediction["top_classes"]), hide_index=True)

        with right:
            st.bar_chart(probabilities.set_index("class"))
            st.dataframe(probabilities, hide_index=True, use_container_width=True)
