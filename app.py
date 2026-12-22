import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from features import INPUT_COLUMNS, RANGES, validate_inputs

ROOT = Path(__file__).resolve().parent

DESCRIPTIONS = {
    "tau1": "Reaction time, producer node (s)",
    "tau2": "Reaction time, consumer 1 (s)",
    "tau3": "Reaction time, consumer 2 (s)",
    "tau4": "Reaction time, consumer 3 (s)",
    "p2": "Power, consumer 1 (negative)",
    "p3": "Power, consumer 2 (negative)",
    "p4": "Power, consumer 3 (negative)",
    "g1": "Price elasticity, producer node",
    "g2": "Price elasticity, consumer 1",
    "g3": "Price elasticity, consumer 2",
    "g4": "Price elasticity, consumer 3",
}

st.set_page_config(page_title="Grid Stability Checker", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(ROOT / "models" / "grid_pipeline.joblib")
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    background = pd.read_csv(ROOT / "models" / "background.csv")
    return model, meta, background


def set_example(values):
    for column in INPUT_COLUMNS:
        st.session_state[column] = float(values[column])


def explain(model, background, row):
    def predict(values):
        return model.predict_proba(pd.DataFrame(values, columns=INPUT_COLUMNS))[:, 1]

    explainer = shap.Explainer(predict, shap.maskers.Independent(background), algorithm="permutation")
    return explainer(row, max_evals=400, silent=True)[0]


model, meta, background = load_artifacts()

if list(meta["input_columns"]) != INPUT_COLUMNS:
    st.error("The saved model and this app use different feature schemas. Retrain the model or update the app.")
    st.stop()

st.title("Smart Grid Stability Checker")
st.write(
    "Enter the design parameters of a 4-node decentralised grid (one producer, three consumers) "
    "to get a quick stability estimate before running a full simulation."
)

with st.sidebar:
    st.header("Quick examples")
    st.button("Load a stable example", on_click=set_example, args=(meta["examples"]["stable"],))
    st.button("Load an unstable example", on_click=set_example, args=(meta["examples"]["unstable"],))
    st.header("About the model")
    st.write(f"Model: {meta['model_name']}")
    st.write(f"Probability handling: {meta['probability_note']}")
    st.write(f"Held-out test F1 (unstable class): {meta['test_metrics']['f1']:.3f}")
    st.write(f"Held-out test ROC-AUC: {meta['test_metrics']['roc_auc']:.3f}")
    st.caption("Trained on simulated data. Real grids may behave differently.")

groups = [
    ("Reaction times", ["tau1", "tau2", "tau3", "tau4"]),
    ("Consumer power", ["p2", "p3", "p4"]),
    ("Price elasticity", ["g1", "g2", "g3", "g4"]),
]

with st.form("grid_form"):
    columns = st.columns(3)
    for container, (title, names) in zip(columns, groups):
        with container:
            st.subheader(title)
            for name in names:
                low, high = RANGES[name]
                st.number_input(
                    f"{name}: {DESCRIPTIONS[name]}",
                    min_value=low,
                    max_value=high,
                    value=None,
                    step=0.01,
                    format="%.4f",
                    key=name,
                    placeholder=f"{low} to {high}",
                )
    submitted = st.form_submit_button("Check stability")

if submitted:
    values = {name: st.session_state.get(name) for name in INPUT_COLUMNS}
    errors = validate_inputs(values)
    if errors:
        for message in errors:
            st.error(message)
    else:
        row = pd.DataFrame([values], columns=INPUT_COLUMNS).astype(float)
        score = float(model.predict_proba(row)[0, 1])
        producer = -(values["p2"] + values["p3"] + values["p4"])
        st.caption(f"Producer power p1 is computed as {producer:.3f}.")

        label = "UNSTABLE" if score >= 0.5 else "STABLE"
        left, right = st.columns(2)
        with left:
            if score >= 0.5:
                st.error(f"Predicted: {label}")
            else:
                st.success(f"Predicted: {label}")
            st.metric(meta["score_label"], f"{score:.1%}")
            st.progress(min(max(score, 0.0), 1.0))
            if 0.35 <= score <= 0.65:
                st.warning("This design is close to the decision boundary. Confirm it with a full simulation.")
            st.caption(meta["probability_note"])

        with right:
            st.subheader("Why this prediction")
            explanation = explain(model, background, row)
            shap.plots.waterfall(explanation, show=False)
            st.pyplot(plt.gcf())
            plt.close("all")

        order = np.argsort(-np.abs(explanation.values))[:3]
        for index in order:
            effect = explanation.values[index]
            direction = "raises" if effect > 0 else "lowers"
            st.write(
                f"- **{INPUT_COLUMNS[index]}** = {row.iloc[0, index]:.3f} {direction} the instability score by {abs(effect):.3f}."
            )
