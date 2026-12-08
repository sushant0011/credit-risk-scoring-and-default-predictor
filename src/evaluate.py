import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_score, recall_score, f1_score, accuracy_score)


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def best_threshold(y, p):
    """F1 maximize karne wala threshold (imbalance me 0.5 kaam nahi karta)."""
    ts = np.linspace(0.02, 0.6, 117)
    f1s = [f1_score(y, p >= t) for t in ts]
    return float(ts[int(np.argmax(f1s))])


def summarize(name, y, p, thr):
    pred = (p >= thr).astype(int)
    auc = roc_auc_score(y, p)
    return {"model": name, "ROC_AUC": auc, "Gini": 2 * auc - 1, "KS": ks_stat(y, p),
            "PR_AUC": average_precision_score(y, p), "threshold": thr,
            "precision": precision_score(y, pred), "recall": recall_score(y, pred),
            "F1": f1_score(y, pred), "accuracy": accuracy_score(y, pred)}


def psi(expected, actual, bins=10):
    """Population Stability Index (score drift monitoring)."""
    qs = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    qs[0], qs[-1] = -np.inf, np.inf
    e = np.histogram(expected, qs)[0] / len(expected) + 1e-6
    a = np.histogram(actual, qs)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))
