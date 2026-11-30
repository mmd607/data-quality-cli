"""Distribution drift between a reference and a current dataset.

Per column:
- numeric: Population Stability Index on reference-quantile bins + two-sample KS test
- categorical: PSI on category frequencies + chi-square test

Multivariate: a "domain classifier" learns to tell reference rows from current
rows. ROC-AUC near 0.5 means no detectable shift; its feature importances
point to what changed, including interactions per-column tests cannot see.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .profile import column_kind

EPS = 1e-6
PSI_WARN, PSI_ALERT = 0.1, 0.25


def psi(ref_frac: np.ndarray, cur_frac: np.ndarray) -> float:
    r = np.clip(ref_frac, EPS, None)
    c = np.clip(cur_frac, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def numeric_drift(ref: pd.Series, cur: pd.Series, bins: int = 10) -> dict:
    r, c = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    rf = np.histogram(r, edges)[0] / max(len(r), 1)
    cf = np.histogram(c, edges)[0] / max(len(c), 1)
    ks = stats.ks_2samp(r, c)
    return {
        "psi": psi(rf, cf),
        "test": "ks",
        "statistic": float(ks.statistic),
        "p_value": float(ks.pvalue),
        "ref_mean": float(r.mean()),
        "cur_mean": float(c.mean()),
    }


def categorical_drift(ref: pd.Series, cur: pd.Series) -> dict:
    r, c = ref.astype("string").fillna("<NA>"), cur.astype("string").fillna("<NA>")
    cats = sorted(set(r.unique()) | set(c.unique()))
    rc = r.value_counts().reindex(cats, fill_value=0).to_numpy()
    cc = c.value_counts().reindex(cats, fill_value=0).to_numpy()
    chi2, p, _, _ = stats.chi2_contingency(np.vstack([rc, cc]) + 0.5)
    new = sorted(set(c.unique()) - set(r.unique()))
    return {
        "psi": psi(rc / rc.sum(), cc / cc.sum()),
        "test": "chi2",
        "statistic": float(chi2),
        "p_value": float(p),
        "new_categories": ", ".join(new[:5]),
    }


def is_identifier(s: pd.Series) -> bool:
    """Near-unique non-numeric columns (IDs, free text) have no meaningful distribution."""
    return column_kind(s) != "numeric" and s.nunique(dropna=True) > max(50, 0.5 * len(s))


def comparable_columns(ref: pd.DataFrame, cur: pd.DataFrame) -> tuple[list[str], list[str]]:
    shared = list(ref.columns.intersection(cur.columns))
    skipped = [c for c in shared if is_identifier(ref[c]) or is_identifier(cur[c])]
    return [c for c in shared if c not in skipped], skipped


def column_drift(ref: pd.DataFrame, cur: pd.DataFrame, alpha: float = 0.01) -> pd.DataFrame:
    rows = []
    cols, skipped = comparable_columns(ref, cur)
    for col in cols:
        if column_kind(ref[col]) == "numeric" and column_kind(cur[col]) == "numeric":
            d = numeric_drift(ref[col], cur[col])
        else:
            d = categorical_drift(ref[col], cur[col])
        level = "alert" if d["psi"] >= PSI_ALERT else "warn" if d["psi"] >= PSI_WARN else "ok"
        if level == "ok" and d["p_value"] < alpha:
            level = "warn"
        rows.append({"column": col, "level": level, **d})
    rows += [{"column": c, "level": "skipped", "psi": float("nan"), "test": "identifier-like"} for c in skipped]
    order = {"alert": 0, "warn": 1, "ok": 2, "skipped": 3}
    out = pd.DataFrame(rows)
    return out.sort_values(["level", "psi"], key=lambda s: s.map(order) if s.name == "level" else -s.fillna(-1)).reset_index(drop=True)


def domain_classifier(ref: pd.DataFrame, cur: pd.DataFrame, seed: int = 0) -> dict:
    cols, _ = comparable_columns(ref, cur)
    X = pd.concat([ref[cols], cur[cols]], ignore_index=True)
    for c in list(cols):
        if column_kind(X[c]) != "numeric":
            if X[c].nunique() > 250:  # beyond the native categorical limit of the model
                X = X.drop(columns=c)
                cols.remove(c)
                continue
            X[c] = X[c].astype("string").astype("category")
    y = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    clf = HistGradientBoostingClassifier(max_iter=150, categorical_features="from_dtype", random_state=seed)
    clf.fit(X_tr, y_tr)
    auc = float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))
    imp = permutation_importance(clf, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=seed)
    ranking = pd.Series(imp.importances_mean, index=cols).sort_values(ascending=False)
    return {"auc": auc, "top_features": ranking.head(5).round(4).to_dict()}
