"""
Small demo app: enter GRE/TOEFL/CGPA-style inputs, see this project's model
output. Run with: streamlit run app/streamlit_app.py

This is a demonstration of the model built in run_analysis.py, not a
chancing tool of any kind -- see the banner below and README.md.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import FEATURES, load_split
from src.models import build_models

st.set_page_config(page_title="Grad Admission Model Demo", page_icon="🎓", layout="centered")


@st.cache_resource
def get_trained_model():
    X_train, X_test, y_train, y_test, _, _ = load_split()
    models = build_models()
    # Linear Regression was the best model on the held-out test set in this
    # project's run (see results/results_table.csv) -- retrain it here so
    # the demo doesn't depend on a pickled artifact.
    model = models["Linear Regression"]
    model.fit(X_train, y_train)
    return model


st.error(
    "⚠️ **This is a demonstration of a graduate-school admissions model, trained on "
    "international-applicant data (GRE/TOEFL/CGPA). It is NOT a U.S. undergraduate college "
    "chancing tool, was never built or validated as one, and its output should not inform any "
    "real college application decision.** See this project's README for why no such tool can "
    "responsibly exist today.",
    icon="⚠️",
)

st.title("🎓 Graduate Admission Model -- Interactive Demo")
st.caption(
    "Trained on the Kaggle \"Graduate Admission 2\" dataset (Acharya). "
    "Predicts the dataset's continuous \"Chance of Admit\" label for a grad-school, "
    "international-applicant profile."
)

model = get_trained_model()

col1, col2 = st.columns(2)
with col1:
    gre = st.slider("GRE Score", 260, 340, 315)
    toefl = st.slider("TOEFL Score", 0, 120, 105)
    rating = st.slider("University Rating (target school, 1-5)", 1, 5, 3)
    sop = st.slider("Statement of Purpose strength (1-5)", 1.0, 5.0, 3.5, step=0.5)
with col2:
    lor = st.slider("Letter of Recommendation strength (1-5)", 1.0, 5.0, 3.5, step=0.5)
    cgpa = st.slider("Undergraduate CGPA (out of 10)", 0.0, 10.0, 8.5, step=0.01)
    research = st.radio("Research experience?", ["No", "Yes"], horizontal=True)

inputs = {
    "GRE Score": gre,
    "TOEFL Score": toefl,
    "University Rating": rating,
    "SOP": sop,
    "LOR": lor,
    "CGPA": cgpa,
    "Research": 1 if research == "Yes" else 0,
}
X = pd.DataFrame([inputs])[FEATURES]
pred = float(model.predict(X)[0])
pred = min(max(pred, 0.0), 1.0)

st.divider()
st.metric("Predicted \"Chance of Admit\" (this dataset's label, not a real-world probability)", f"{pred:.0%}")
st.caption(
    "Remember: this number describes the pattern this specific ~500-row grad-school dataset "
    "learned, not this applicant's real chances at any real school -- and see the calibration "
    "curve in the README for how loosely even that number should be trusted."
)
