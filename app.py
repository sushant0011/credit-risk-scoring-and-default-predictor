import joblib
import pandas as pd
import streamlit as st
from src.data import clean, add_features, LATE_COLS
from src.scorecard import risk_band

st.set_page_config(page_title="Credit Risk Scoring", page_icon="💳", layout="centered")
st.title("💳 Credit Risk Scoring & Default Predictor")


@st.cache_resource
def load():
    return joblib.load("models/scorecard_model.joblib"), joblib.load("models/xgb_model.joblib")


try:
    sc, xg = load()
except FileNotFoundError:
    st.error("Models nahi mile. Pehle `python run_pipeline.py` chalao.")
    st.stop()

c1, c2 = st.columns(2)
age = c1.number_input("Age", 18, 100, 40)
income = c2.number_input("Monthly income (0 = unknown)", 0, 200000, 5000, step=500)
util = c1.slider("Credit utilization (balance / limit)", 0.0, 2.0, 0.3, 0.01)
debt = c2.number_input("Debt ratio", 0.0, 5.0, 0.35, step=0.05)
dep = c1.number_input("Dependents", 0, 8, 1)
lines = c2.number_input("Open credit lines / loans", 0, 40, 8)
re_loans = c1.number_input("Real-estate loans", 0, 10, 1)
p30 = c2.number_input("Times 30-59 days past due", 0, 10, 0)
p60 = c1.number_input("Times 60-89 days past due", 0, 10, 0)
p90 = c2.number_input("Times 90+ days late", 0, 10, 0)

if st.button("Check Score", type="primary"):
    row = pd.DataFrame([{
        "RevolvingUtilizationOfUnsecuredLines": util, "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": p30, "DebtRatio": debt,
        "MonthlyIncome": income if income > 0 else None,
        "NumberOfOpenCreditLinesAndLoans": lines, "NumberOfTimes90DaysLate": p90,
        "NumberRealEstateLoansOrLines": re_loans,
        "NumberOfTime60-89DaysPastDueNotWorse": p60, "NumberOfDependents": dep}])
    X = add_features(clean(row, sc["fill"]))
    W = sc["binner"].transform(X[sc["all_features"]])[sc["features"]]
    pd_lr = float(sc["lr"].predict_proba(W)[:, 1][0])
    score = float(sc["scaler"].score(pd_lr))
    pd_xgb = float(xg["model"].predict_proba(X[xg["features"]])[:, 1][0])

    m1, m2, m3 = st.columns(3)
    m1.metric("Credit score", f"{score:.0f}")
    m2.metric("Default probability (scorecard)", f"{pd_lr:.1%}")
    m3.metric("Default probability (XGBoost)", f"{pd_xgb:.1%}")
    band = risk_band(score)[0]
    (st.error if "High" in band else st.warning if band == "Medium Risk" else st.success)(f"Risk band: **{band}**")
    decision = "Review / Reject" if pd_xgb >= xg["threshold"] else "Approve"
    st.info(f"According to XGBoost threshold ({xg['threshold']:.2f}) the suggestion is: **{decision}**")
