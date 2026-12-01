"""
Credit Default Risk Predictor – Streamlit app
Run:  streamlit run app.py
(Run `python train_model.py` first to create model/credit_model.joblib)
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import credit_utils as cu  # needed so joblib can unpickle the feature function

BASE = Path(__file__).parent
st.set_page_config(page_title="Credit Default Risk Predictor", page_icon="💳", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model" / "credit_model.joblib")


@st.cache_data
def load_meta():
    with open(BASE / "model" / "metrics.json") as f:
        meta = json.load(f)
    comp = pd.read_csv(BASE / "model" / "model_comparison.csv")
    return meta, comp


try:
    model = load_model()
    meta, comp = load_meta()
except FileNotFoundError:
    st.error("Model files not found. Run `python train_model.py` first.")
    st.stop()

st.title("💳 Credit Default Risk Predictor")
st.caption(f"Model: **{meta['best_model']}** · hold-out ROC-AUC "
           f"**{meta['best_metrics']['ROC-AUC']:.3f}** · trained on {meta['clean_rows']:,} customers")

tab_pred, tab_perf, tab_eda = st.tabs(["🔮 Predict", "📊 Model performance", "🔍 Data insights"])

# ------------------------------------------------------------------ PREDICT TAB
with tab_pred:
    st.subheader("Enter the applicant's details")
    left, right = st.columns([1.1, 1])

    with left:
        c1, c2 = st.columns(2)
        age = c1.number_input("Age (years)", 18, 100, 40)
        income = c2.number_input("Monthly income ($)", 0, 250000, 5000, step=250,
                                 help="Enter 0 if unknown / unemployed")
        dependents = c1.number_input("Number of dependents", 0, 15, 0)
        open_credit = c2.number_input("Open credit lines & loans", 0, 60, 8)
        real_estate = c1.number_input("Real-estate loans / lines", 0, 30, 1)
        rev_util = c2.slider("Revolving credit utilisation (balance ÷ limit)", 0.0, 2.0, 0.40, 0.01,
                             help="1.0 = fully maxed out cards; >1 means over the limit")
        debt_ratio = st.slider("Debt-to-income ratio (monthly debt payments ÷ income)", 0.0, 5.0, 0.35, 0.01)

        st.markdown("**Payment history (last 2 years)**")
        p1, p2, p3 = st.columns(3)
        late_30 = p1.number_input("Times 30–59 days late", 0, 20, 0)
        late_60 = p2.number_input("Times 60–89 days late", 0, 20, 0)
        late_90 = p3.number_input("Times 90+ days late", 0, 20, 0)

        threshold = st.slider("Decision threshold (flag as 'at risk' when probability ≥)", 0.10, 0.90, 0.50, 0.05,
                              help="Lower = catch more defaulters but more false alarms. "
                                   "The dataset is 50/50 balanced, so 0.50 is the natural default.")
        go = st.button("Predict risk", type="primary", use_container_width=True)

    with right:
        if go:
            row = pd.DataFrame([{
                "rev_util": rev_util, "age": age, "late_30_59": late_30, "debt_ratio": debt_ratio,
                "monthly_inc": income, "open_credit": open_credit, "late_90": late_90,
                "real_estate": real_estate, "late_60_89": late_60, "dependents": dependents,
            }])[cu.RAW_FEATURES]
            prob = float(model.predict_proba(row)[0, 1])
            at_risk = prob >= threshold

            if prob >= 0.75:
                band, colour = "VERY HIGH", "#c1121f"
            elif prob >= 0.55:
                band, colour = "HIGH", "#e76f51"
            elif prob >= 0.35:
                band, colour = "MODERATE", "#f4a261"
            else:
                band, colour = "LOW", "#2a9d8f"

            st.subheader("Result")
            if at_risk:
                st.error("⚠️ **AT RISK of credit default**")
            else:
                st.success("✅ **NOT at risk of default**")
            m1, m2 = st.columns(2)
            m1.metric("Default probability", f"{prob:.1%}")
            m2.metric("Risk band", band)
            st.progress(min(max(prob, 0.0), 1.0))

            # Gauge-style bar
            fig, ax = plt.subplots(figsize=(6, 1.1))
            ax.barh([0], [1], color="#e9ecef")
            ax.barh([0], [prob], color=colour)
            ax.axvline(threshold, color="black", ls="--", lw=1.5)
            ax.set_xlim(0, 1)
            ax.set_yticks([])
            ax.set_xlabel("Predicted default probability (dashed line = threshold)")
            st.pyplot(fig)

            # Plain-language risk factors
            st.markdown("**Key factors in this profile**")
            notes = []
            if rev_util > 0.9:
                notes.append("🔺 Credit cards are close to / over their limit.")
            elif rev_util < 0.3:
                notes.append("🔻 Low credit utilisation (good sign).")
            if late_30 + late_60 + late_90 > 0:
                notes.append(f"🔺 {late_30 + late_60 + late_90} late payment(s) on record"
                             + (" including 90+ days late (strongest warning sign)." if late_90 else "."))
            else:
                notes.append("🔻 No late payments on record (good sign).")
            if age < 30:
                notes.append("🔺 Younger borrowers default more often in this dataset.")
            elif age >= 60:
                notes.append("🔻 Older borrowers default less often in this dataset.")
            if income == 0:
                notes.append("🔺 No income reported; debt-ratio is treated as unknown.")
            if debt_ratio > 1:
                notes.append("🔺 Debt payments exceed income.")
            for n in notes:
                st.write(n)

            st.caption("⚠️ Decision-support only. The training data is a balanced benchmark sample "
                       "(50% defaulters), so absolute probabilities read higher than real-world default "
                       "rates (~7%). Use the result for ranking/relative risk, not as a final lending decision.")
        else:
            st.info("Fill in the form and click **Predict risk**.")

# ------------------------------------------------------------------ PERFORMANCE TAB
with tab_perf:
    st.subheader("Model comparison (hold-out test set)")
    show = comp.drop(columns=["CV AUC (std)", "Train time (s)"]).round(4)
    st.dataframe(show.style.background_gradient(cmap="YlGnBu", subset=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]),
                 use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    for col, img in [(c1, "06_model_comparison_bar"), (c2, "08_roc_curves"),
                     (c1, "07_model_metric_heatmap"), (c2, "11_feature_importance"),
                     (c1, "09_confusion_matrix"), (c2, "12_threshold_tradeoff")]:
        p = BASE / "charts" / f"{img}.png"
        if p.exists():
            col.image(str(p), use_container_width=True)

# ------------------------------------------------------------------ EDA TAB
with tab_eda:
    st.subheader("What the data says")
    for img in ["01_class_balance", "03_default_rate_drivers", "02_feature_distributions",
                "04_correlation_heatmap", "05_outlier_capping"]:
        p = BASE / "charts" / f"{img}.png"
        if p.exists():
            st.image(str(p), use_container_width=True)
