import os
import numpy as np
import pandas as pd

TARGET = "SeriousDlqin2yrs"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
LATE_COLS = ["NumberOfTime30-59DaysPastDueNotWorse",
             "NumberOfTimes90DaysLate", "NumberOfTime60-89DaysPastDueNotWorse"]


def generate_synthetic(n=60000, seed=42):
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(52, 14, n), 21, 95).round()
    income = np.exp(rng.normal(8.7, 0.55, n)).round()
    util = np.clip(rng.beta(1.2, 3.0, n) * rng.choice([1, 1, 1, 1.6], n), 0, 3)
    debt_ratio = np.clip(rng.lognormal(-1.0, 0.9, n), 0, 5000)
    dep = rng.poisson(0.8, n).astype(float)
    open_lines = np.clip(rng.poisson(8, n), 0, 40)
    re_loans = np.clip(rng.poisson(1.0, n), 0, 10)
    base_late = np.clip(0.9 * util + 0.015 * (50 - age) / 10, 0, None)
    p30 = rng.poisson(0.12 + 0.55 * base_late).clip(0, 12)
    p60 = rng.poisson(0.05 + 0.30 * base_late + 0.15 * p30).clip(0, 10)
    p90 = rng.poisson(0.03 + 0.25 * base_late + 0.25 * p60).clip(0, 10)

    z = (-4.0 + 1.5 * np.minimum(util, 1.5) - 0.025 * (age - 50)
         + 0.35 * p30 + 0.55 * p60 + 0.8 * p90
         + 0.25 * np.log1p(debt_ratio) - 0.30 * (np.log(income) - 8.7)
         + 0.05 * dep + rng.normal(0, 0.25, n))
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

    df = pd.DataFrame({
        TARGET: y,
        "RevolvingUtilizationOfUnsecuredLines": util.round(4),
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": p30,
        "DebtRatio": debt_ratio.round(4),
        "MonthlyIncome": income,
        "NumberOfOpenCreditLinesAndLoans": open_lines,
        "NumberOfTimes90DaysLate": p90,
        "NumberRealEstateLoansOrLines": re_loans,
        "NumberOfTime60-89DaysPastDueNotWorse": p60,
        "NumberOfDependents": dep,
    })

    df.loc[rng.random(n) < 0.20, "MonthlyIncome"] = np.nan
    df.loc[rng.random(n) < 0.026, "NumberOfDependents"] = np.nan
    bad = rng.random(n) < 0.0015
    for c in LATE_COLS:
        df.loc[bad, c] = 98
    return df


def load_raw():
    real = os.path.join(DATA_DIR, "cs-training.csv")
    if os.path.exists(real):
        df = pd.read_csv(real)
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        return df, "real (Give Me Some Credit)"
    path = os.path.join(DATA_DIR, "synthetic_credit_data.csv")
    if os.path.exists(path):
        return pd.read_csv(path), "synthetic"
    df = generate_synthetic()
    df.to_csv(path, index=False)
    return df, "synthetic"


DEFAULT_FILL = {"MonthlyIncome": 5400.0, "late": 0.0}


def clean(df, fill=None):
    df = df.copy()
    fill = fill or DEFAULT_FILL
    for c in LATE_COLS:                      
        df[c] = df[c].where(df[c] < 90, np.nan).fillna(fill["late"]).clip(upper=10)
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=2)
    df["DebtRatio"] = df["DebtRatio"].clip(upper=fill.get("debt_cap", 5.0))
    df["MonthlyIncome_missing"] = df["MonthlyIncome"].isna().astype(int)
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(fill["MonthlyIncome"]).clip(upper=50000)
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0).clip(upper=8)
    return df


def fit_fill(df):
    return {"MonthlyIncome": float(df["MonthlyIncome"].median()), "late": 0.0,
            "debt_cap": float(df["DebtRatio"].quantile(0.95))}


def add_features(df):
    df = df.copy()
    df["TotalPastDue"] = df[LATE_COLS].sum(axis=1)
    df["IncomePerPerson"] = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)
    df["HasSevereDelinq"] = (df["NumberOfTimes90DaysLate"] > 0).astype(int)
    return df
