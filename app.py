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


@st.cache_data
def load_data_summary():
    # Aggregate statistics only; the public app does not need borrower-level data.
    with open(BASE / "model" / "data_summary.json") as f:
        return json.load(f)


try:
    model = load_model()
    meta, comp = load_meta()
except FileNotFoundError:
    st.error("Model files not found. Run `python train_model.py` first.")
    st.stop()

st.title("💳 Credit Default Risk Predictor")
st.caption(f"Model: **{meta['best_model']}** · hold-out ROC-AUC "
           f"**{meta['best_metrics']['ROC-AUC']:.3f}** · trained on {meta['train_rows']:,} records")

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
    summary = load_data_summary()
    st.subheader("Dataset overview")
    st.write("We use a personal-credit benchmark to predict serious delinquency within the next "
             "two years from a borrower's financial profile and past payment history.")
    st.caption(f"Source: [{summary['source_name']}]({summary['source_url']}). "
               "One row is a borrower record. The CSV has no borrower ID or observation-date column, "
               "so the row count is not a verified count of unique people and does not define a calendar period.")

    overview = st.columns(4)
    overview[0].metric("Original records", f"{summary['raw_rows']:,}")
    overview[1].metric("Records after cleaning", f"{summary['clean_rows']:,}")
    overview[2].metric("Original features", len(summary["original_features"]))
    overview[3].metric("Final model inputs", len(summary["final_features"]))

    st.caption("Read this table: each row describes the sample or a data-preparation step. "
               "The target is separate from the input features.")
    st.table(pd.DataFrame([
        {"Item": "Original CSV structure", "Description": "16,714 records; 11 columns = 10 features + 1 target"},
        {"Item": "Cleaning", "Description": "2 exact duplicate records removed; 16,712 records retained"},
        {"Item": "Blank / null cells in the original CSV", "Description": f"{summary['null_cells_raw']:,}; zero values and special codes still require separate handling"},
        {"Item": "Training sample", "Description": f"{meta['train_rows']:,} records (approximately 80%); 5-fold stratified CV within this sample"},
        {"Item": "Hold-out test sample", "Description": f"{meta['test_rows']:,} records (approximately 20%)"},
        {"Item": "Observed outcome: 0", "Description": f"{summary['class_counts']['0']:,} records with no serious-delinquency event in the two-year outcome window"},
        {"Item": "Observed outcome: 1", "Description": f"{summary['class_counts']['1']:,} records with a serious-delinquency event in the two-year outcome window"},
    ]))

    st.info("**Target: `dlq_2yrs`** — **0 = no serious delinquency**; "
            "**1 = serious delinquency (90+ days past due) within the next two years**. "
            "The charts use 'default' as shorthand for this target; it does not necessarily mean bankruptcy. "
            "These are observed outcomes, not model predictions. The sample is approximately 50/50 balanced, "
            "so its event rates should not be read as population default rates.")

    st.subheader("Feature dictionary: 10 original features")
    st.caption("Rows are input features; columns explain their meaning, units and use in the saved model. "
               "The three historical late-payment features describe past behaviour; `dlq_2yrs` describes the future outcome.")
    original_features = [
        ("rev_util", "Revolving credit utilisation: outstanding revolving balances divided by credit limits.", "Ratio: 0.40 = 40%; 1.00 = 100%", "Retained"),
        ("age", "Age of the borrower.", "Years", "Retained"),
        ("late_30_59", "Historical number of times a payment was 30–59 days past due, but not worse.", "Count", "Retained"),
        ("debt_ratio", "Monthly debt obligations divided by monthly income; a measure of debt burden.", "Ratio: 0.35 = 35%", "Retained"),
        ("monthly_inc", "Reported monthly income of the borrower.", "US dollars per month", "Retained"),
        ("open_credit", "Number of open revolving credit lines and installment loans.", "Count of accounts / loans", "Retained"),
        ("late_90", "Historical number of times a payment was at least 90 days past due.", "Count", "Retained"),
        ("real_estate", "Number of real-estate loans or credit lines, including mortgages and home-equity lines.", "Count", "Excluded from the final model"),
        ("late_60_89", "Historical number of times a payment was 60–89 days past due, but not worse.", "Count", "Retained"),
        ("dependents", "Number of people supported by the borrower, excluding the borrower.", "Count of dependents", "Retained"),
    ]
    st.table(pd.DataFrame(original_features, columns=["Feature", "Meaning", "Unit / example", "Model use"]))

    st.subheader("Feature engineering: 4 added features, 13 final inputs")
    st.write("The saved pipeline adds **4 features** and removes **1 original feature** (`real_estate`): "
             "**10 − 1 + 4 = 13 final model inputs**. The target is not included in this count.")
    st.caption("Rows are derived features. Formulas use the processed inputs: the three late counts are "
               "neutralised for codes 96/98 and capped at 15 each; monthly income is capped at $30,000.")
    engineered_features = [
        ("total_late", "late_30_59 + late_60_89 + late_90, after processing", "Summarises historical delinquency across the three severity categories; not a verified count of distinct events."),
        ("income_per_person", "Processed monthly_inc ÷ (dependents + 1)", "Income adjusted for the number of people supported. Example: $6,000 ÷ (2 + 1) = $2,000. This is a proxy, not verified household per-capita income."),
        ("income_missing", "1 if reported monthly_inc ≤ 0; otherwise 0", "Flags zero / non-positive reported income. A value of 1 does not by itself establish that the original cell was blank."),
        ("late_code_flag", "1 if any original late-payment count equals 96 or 98; otherwise 0", "Preserves the presence of a suspected special code when that count is set to 0. Treating 96/98 as special codes is a project modeling assumption."),
    ]
    st.table(pd.DataFrame(engineered_features, columns=["Added feature", "Definition / formula", "Interpretation"]))
    st.caption("For the two binary flags above, **1 means the condition is present** and **0 means it is absent**. "
               "These flag values are different from the outcome label 0/1.")

    with st.expander("Descriptive statistics and data-quality details"):
        st.write("**Before feature engineering** describes the 16,712 retained records, before capping, "
                 "code replacement or imputation. **After feature engineering** describes the 13 final input columns.")
        stage = st.radio("Summary stage", ["Before feature engineering", "After feature engineering"], horizontal=True)
        summary_key = "original_summary" if stage == "Before feature engineering" else "processed_summary"
        st.caption("Rows = features. Count = non-null observations; Mean = average; Std. dev. = standard deviation; "
                   "Min / Max = smallest / largest value; 25%, Median and 75% = quartiles. Units follow the feature dictionary. "
                   "The outcome target is excluded from this table.")
        desc = pd.DataFrame(summary[summary_key]).set_index("Feature")
        formats = {c: "{:,.2f}" for c in desc.columns}
        formats["Count"] = "{:,.0f}"
        st.dataframe(desc.style.format(formats), width="stretch", height=540)
        st.caption("The before-processing maximum can include extreme values and suspected codes 96/98. "
                   "It is not a statement that those values are valid late-payment counts.")
        st.write(f"After duplicate removal, **{summary['special_code_records_clean']:,} records** contain a 96/98 code "
                 f"in at least one late-payment column (**{summary['special_code_records_raw']:,} before deduplication**). "
                 f"There are **{summary['zero_or_negative_income_records_clean']:,} records** with zero / non-positive income. "
                 "For those income records, the pipeline replaces the debt ratio with 0.35 and preserves an income flag. "
                 "Fixed caps are 2.0 for utilisation, 5.0 for debt ratio, $30,000 for monthly income and 15 for each late count. "
                 "Capping changes values; it does not remove records.")

    st.divider()
    st.subheader("Charts and reading guides")
    st.caption("These charts describe the retained benchmark sample. Each guide explains that figure's own axes "
               "and colours; the colour meanings are not the same in every figure.")
    chart_guides = [
        ("01_class_balance", "1. Target distribution", """
**X-axis:** the observed outcome classes: **0 = no serious delinquency**, **1 = serious delinquency within two years**.  
**Y-axis:** number of borrower records in each class.  
**Colours:** teal = class 0; orange = class 1. The labels above the bars are record counts.  
**How to read it:** 8,357 versus 8,355 records shows an approximately balanced benchmark, not the natural default rate in a lending population.
"""),
        ("03_default_rate_drivers", "2. Observed event rates by payment history and age", """
**X-axis:** past 30–59-day late-payment counts (left), past 90+-day late-payment counts (middle), and age bands (right). **5+** groups counts of five or more. Here, **0 on a count axis means no recorded past late payments**, not outcome class 0.  
**Y-axis:** percentage of records in each group with **dlq_2yrs = 1**: event records ÷ all records in the group × 100.  
**Colours:** orange identifies the two payment-history panels; dark blue identifies the age panel. The colours do not split class 0 and class 1 in this figure.  
**How to read it:** a bar at 80% means 80% of that group's records have the future event. This is a sample association, not an individual prediction or evidence of causation.
"""),
        ("02_feature_distributions", "3. Feature distributions by observed outcome", """
**X-axis:** the feature named above each panel: utilisation and debt ratio are ratios, age is in years, monthly income is in dollars, and credit accounts and dependents are counts. Values are shown after processing and capping.  
**Y-axis:** probability **density**, not record counts or the probability of default. Each class is normalised separately so its histogram has total area 1; a density height can exceed 1.  
**Colours / legend:** teal **0** = no future serious delinquency; orange **1** = future serious delinquency. Overlap means the two groups share similar feature values.  
**How to read it:** compare where each group's distribution is concentrated. A taller orange bar does not directly give P(event | feature value).
"""),
        ("04_correlation_heatmap", "4. Correlation between features and the target", """
**X-axis and Y-axis:** the same list of processed features plus **DEFAULT (target)**, which is dlq_2yrs. Each cell compares its row variable with its column variable.  
**Colours:** red = positive Pearson correlation; blue = negative correlation; near-white = correlation close to zero. Darker shades indicate a larger magnitude; the colour bar provides the scale.  
**Numbers:** coefficients range from −1 to +1. The diagonal is 1 because a variable is perfectly correlated with itself. These coefficients are not class labels 0/1 or predicted probabilities.  
**How to read it:** use the target row or column to inspect association with the future event. Correlation does not measure causality or the full importance of a feature in a nonlinear model.
"""),
        ("05_outlier_capping", "5. Values before and after outlier handling", """
**X-axis:** **Raw** = retained records before feature engineering; **Capped** = values after the saved pipeline's processing.  
**Y-axis:** a base-10 log display: log10(value + 0.001) for utilisation and debt ratio; log10(income + 1) for monthly income. It is not the original ratio / dollar scale, and a negative log value does not mean negative income or debt.  
**Colours:** grey = Raw; teal = Capped. These colours do not represent outcome classes. The middle line is the median, the box spans the 25th–75th percentiles, and circles are observations beyond the box-plot whiskers.  
**How to read it:** caps reduce the influence of very large values without deleting records. Some circles can remain after capping. The debt-ratio comparison also includes replacement of the ratio for zero-income records, so it reflects more than capping alone.
"""),
    ]
    for img, title, guide in chart_guides:
        st.subheader(title)
        st.markdown(guide)
        p = BASE / "charts" / f"{img}.png"
        if p.exists():
            st.image(str(p), width="stretch")
