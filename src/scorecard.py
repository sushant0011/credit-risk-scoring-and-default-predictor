import numpy as np
import pandas as pd

EPS = 0.5


class WoEBinner:
    """Quantile binning + Weight of Evidence. target 1 = bad (default)."""

    def __init__(self, n_bins=8):
        self.n_bins = n_bins
        self.edges, self.woe, self.iv = {}, {}, {}

    def _bin(self, s, edges):
        return np.clip(np.searchsorted(edges, s.values, side="right") - 1, 0, len(edges) - 2)

    def fit(self, X, y):
        tot_good, tot_bad = (y == 0).sum(), (y == 1).sum()
        for c in X.columns:
            qs = np.unique(np.quantile(X[c], np.linspace(0, 1, self.n_bins + 1)))
            if len(qs) < 3:
                qs = np.unique(np.append(qs, qs[-1] + 1))
            qs[0], qs[-1] = -np.inf, np.inf
            b = self._bin(X[c], qs)
            tab = pd.DataFrame({"b": b, "y": y.values}).groupby("b")["y"].agg(["count", "sum"])
            tab["bad"], tab["good"] = tab["sum"], tab["count"] - tab["sum"]
            dist_g = (tab["good"] + EPS) / tot_good
            dist_b = (tab["bad"] + EPS) / tot_bad
            woe = np.log(dist_g / dist_b)
            self.edges[c] = qs
            self.woe[c] = woe.reindex(range(len(qs) - 1)).fillna(0).values
            self.iv[c] = float(((dist_g - dist_b) * woe).sum())
        return self

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        for c in self.edges:
            out[c] = self.woe[c][self._bin(X[c], self.edges[c])]
        return out

    def iv_table(self):
        t = pd.DataFrame({"feature": list(self.iv), "IV": list(self.iv.values())})
        t["strength"] = pd.cut(t["IV"], [-1, .02, .1, .3, .5, 99],
                               labels=["useless", "weak", "medium", "strong", "suspicious"])
        return t.sort_values("IV", ascending=False).reset_index(drop=True)


class Scaler:
    """Score = offset - factor * ln(odds_bad).  Base 600 @ good:bad = 20:1, PDO = 20."""

    def __init__(self, base_score=600, base_odds=20, pdo=20):
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)

    def score(self, pd_default):
        p = np.clip(pd_default, 1e-6, 1 - 1e-6)
        return np.clip(self.offset + self.factor * np.log((1 - p) / p), 300, 850)


def risk_band(score):
    bins = [0, 560, 585, 610, 625, 1000]
    labels = ["Very High Risk", "High Risk", "Medium Risk", "Low Risk", "Very Low Risk"]
    return pd.cut(pd.Series(np.atleast_1d(score)), bins, labels=labels).astype(str).values


def scorecard_points(binner, lr, features, scaler):
    """Har feature-bin ke liye points table."""
    rows, n = [], len(features)
    for c, coef in zip(features, lr.coef_[0]):
        edges = binner.edges[c]
        for i, w in enumerate(binner.woe[c]):
            pts = -(coef * w + lr.intercept_[0] / n) * scaler.factor + scaler.offset / n
            lo, hi = edges[i], edges[i + 1]
            rows.append({"feature": c, "bin": f"[{lo:.2f}, {hi:.2f})", "WoE": round(w, 3),
                         "points": round(pts, 1)})
    return pd.DataFrame(rows)
