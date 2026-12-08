import json, os, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier
import shap

from src.data import TARGET, load_raw, clean, fit_fill, add_features
from src.scorecard import WoEBinner, Scaler, risk_band, scorecard_points
from src.evaluate import summarize, best_threshold, ks_stat, psi

warnings.filterwarnings("ignore")
SEED = 42
OUT, PLOTS, MODELS = "outputs", "outputs/plots", "models"
for d in (OUT, PLOTS, MODELS):
    os.makedirs(d, exist_ok=True)
sns.set_theme(style="whitegrid")


def savefig(name):
    plt.tight_layout(); plt.savefig(f"{PLOTS}/{name}.png", dpi=130); plt.close()


raw, source = load_raw()
print(f"Data source: {source} | shape={raw.shape} | default rate={raw[TARGET].mean():.2%}")
train_raw, test_raw = train_test_split(raw, test_size=0.2, stratify=raw[TARGET], random_state=SEED)
train_raw, val_raw = train_test_split(train_raw, test_size=0.2, stratify=train_raw[TARGET], random_state=SEED)

fill = fit_fill(train_raw)
prep = lambda d: add_features(clean(d, fill))
tr, va, te = prep(train_raw), prep(val_raw), prep(test_raw)
FEATURES = [c for c in tr.columns if c != TARGET]
Xtr, ytr = tr[FEATURES], tr[TARGET]
Xva, yva = va[FEATURES], va[TARGET]
Xte, yte = te[FEATURES], te[TARGET]

print("\nMissing % (raw):\n", (raw.isna().mean() * 100).round(2)[lambda s: s > 0].to_string())
raw[TARGET].value_counts().plot(kind="bar", color=["#4C72B0", "#C44E52"])
plt.title("Class balance (0 = good, 1 = default)"); plt.xticks(rotation=0); savefig("01_class_balance")

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, c in zip(axes.ravel(), ["age", "MonthlyIncome", "RevolvingUtilizationOfUnsecuredLines",
                                "DebtRatio", "TotalPastDue", "NumberOfOpenCreditLinesAndLoans"]):
    for k, col in [(0, "#4C72B0"), (1, "#C44E52")]:
        sns.kdeplot(tr.loc[ytr == k, c], ax=ax, color=col, label=f"default={k}", fill=True, alpha=.3, warn_singular=False)
    ax.set_title(c, fontsize=9); ax.legend(fontsize=7)
savefig("02_distributions_by_target")

plt.figure(figsize=(10, 8))
sns.heatmap(tr.corr(), cmap="coolwarm", center=0, annot=True, fmt=".1f", annot_kws={"size": 6})
plt.title("Correlation matrix"); savefig("03_correlation")

binner = WoEBinner(n_bins=8).fit(Xtr, ytr)
iv = binner.iv_table(); iv.to_csv(f"{OUT}/information_value.csv", index=False)
print("\nInformation Value:\n", iv.round(3).to_string(index=False))
sel = iv.loc[(iv.IV >= 0.02) & (iv.IV < 0.5), "feature"].tolist()

W = binner.transform(Xtr)[sel]
drop = set()
for i, a in enumerate(sel):
    for b in sel[i + 1:]:
        if abs(W[a].corr(W[b])) > 0.85:
            drop.add(b if iv.set_index("feature").IV[a] >= iv.set_index("feature").IV[b] else a)
SC_FEATURES = [f for f in sel if f not in drop]
print("\nScorecard features:", SC_FEATURES)
iv.set_index("feature").loc[iv.feature, "IV"].plot(kind="barh", figsize=(7, 6), color="#4C72B0")
plt.title("Information Value"); plt.gca().invert_yaxis(); savefig("04_information_value")

Wtr, Wva, Wte = (binner.transform(X)[SC_FEATURES] for X in (Xtr, Xva, Xte))


spw = (ytr == 0).sum() / (ytr == 1).sum()
models = {
    "Logistic (WoE scorecard)": (LogisticRegression(C=1.0, class_weight=None, max_iter=1000), Wtr, Wva, Wte),
    "Random Forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=40, max_depth=10,
                                             class_weight="balanced_subsample", n_jobs=-1, random_state=SEED), Xtr, Xva, Xte),
    "XGBoost": (XGBClassifier(n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.8,
                              colsample_bytree=0.8, min_child_weight=20, scale_pos_weight=spw ** 0.5,
                              eval_metric="auc", n_jobs=-1, random_state=SEED), Xtr, Xva, Xte),
}
results, probs, fitted = [], {}, {}
for name, (m, A, V, T) in models.items():
    m.fit(A, ytr)
    thr = best_threshold(yva, m.predict_proba(V)[:, 1])     
    p = m.predict_proba(T)[:, 1]
    results.append(summarize(name, yte, p, thr)); probs[name] = p; fitted[name] = m
res = pd.DataFrame(results).set_index("model")
res.round(4).to_csv(f"{OUT}/model_comparison.csv")
print("\nTEST SET RESULTS\n", res.round(3).to_string())

plt.figure(figsize=(6, 5))
for n, p in probs.items():
    f, t, _ = roc_curve(yte, p); plt.plot(f, t, label=f"{n} (AUC={res.loc[n,'ROC_AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=.8); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(fontsize=8)
plt.title("ROC curves (test)"); savefig("05_roc")

plt.figure(figsize=(6, 5))
for n, p in probs.items():
    pr, rc, _ = precision_recall_curve(yte, p); plt.plot(rc, pr, label=n)
plt.axhline(yte.mean(), color="k", ls="--", lw=.8); plt.xlabel("Recall"); plt.ylabel("Precision")
plt.legend(fontsize=8); plt.title("Precision-Recall (test)"); savefig("06_pr_curve")

best = res["ROC_AUC"].idxmax()
p_best = probs[best]
f, t, _ = roc_curve(yte, p_best)
plt.figure(figsize=(6, 5)); plt.plot(np.linspace(0, 1, len(t)), t, label="Bad cum %"); plt.plot(np.linspace(0, 1, len(f)), f, label="Good cum %")
plt.title(f"KS plot - {best} (KS={res.loc[best,'KS']:.3f})"); plt.legend(); savefig("07_ks")

ConfusionMatrixDisplay(confusion_matrix(yte, p_best >= res.loc[best, "threshold"]),
                       display_labels=["Good", "Default"]).plot(cmap="Blues")
plt.title(f"Confusion matrix - {best}"); savefig("08_confusion_matrix")

plt.figure(figsize=(5.5, 5))
for n, p in probs.items():
    fp, mp = calibration_curve(yte, p, n_bins=10, strategy="quantile"); plt.plot(mp, fp, "o-", label=n)
plt.plot([0, .5], [0, .5], "k--"); plt.xlabel("Predicted PD"); plt.ylabel("Observed default rate")
plt.legend(fontsize=7); plt.title("Calibration"); savefig("09_calibration")

lr = fitted["Logistic (WoE scorecard)"]
scaler = Scaler(base_score=600, base_odds=20, pdo=20)
test_scores = scaler.score(probs["Logistic (WoE scorecard)"])
train_scores = scaler.score(lr.predict_proba(Wtr)[:, 1])
card = scorecard_points(binner, lr, SC_FEATURES, scaler); card.to_csv(f"{OUT}/scorecard_points.csv", index=False)

bands = pd.DataFrame({"score": test_scores, "band": risk_band(test_scores), "default": yte.values})
band_tab = bands.groupby("band").agg(customers=("default", "size"), default_rate=("default", "mean"),
                                     min_score=("score", "min"), max_score=("score", "max"))
band_tab = band_tab.reindex(["Very High Risk", "High Risk", "Medium Risk", "Low Risk", "Very Low Risk"]).dropna()
band_tab.round(4).to_csv(f"{OUT}/risk_bands.csv")
print("\nRisk bands (test):\n", band_tab.round(3).to_string())
print(f"PSI (train vs test score): {psi(train_scores, test_scores):.4f}  (<0.1 stable)")

plt.figure(figsize=(7, 4))
sns.histplot(x=test_scores, hue=yte.map({0: "Good", 1: "Default"}), bins=40, stat="density", common_norm=False, element="step")
plt.xlabel("Credit score"); plt.title("Score distribution (test)"); savefig("10_score_distribution")
band_tab["default_rate"].plot(kind="bar", color="#C44E52", figsize=(7, 4)); plt.ylabel("Default rate")
plt.title("Default rate by risk band (monotonic hona chahiye)"); plt.xticks(rotation=20); savefig("11_band_default_rate")


joblib.dump({"binner": binner, "lr": lr, "features": SC_FEATURES, "scaler": scaler, "fill": fill,
             "all_features": FEATURES}, f"{MODELS}/scorecard_model.joblib")
joblib.dump({"model": xgb, "features": FEATURES, "fill": fill,
             "threshold": float(res.loc["XGBoost", "threshold"])}, f"{MODELS}/xgb_model.joblib")
json.dump({"data_source": source, "rows": len(raw), "default_rate": float(raw[TARGET].mean()),
           "best_model": best, "scorecard_features": SC_FEATURES,
           "scaling": {"base_score": 600, "base_odds": "20:1", "pdo": 20}},
          open(f"{OUT}/summary.json", "w"), indent=2)
print("\nDone. Artifacts -> outputs/, models/")
