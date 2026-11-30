"""Column profiling."""
from __future__ import annotations

import pandas as pd


def column_kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "categorical"


def profile(df: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        kind = column_kind(s)
        row = {
            "column": col,
            "kind": kind,
            "missing_frac": float(s.isna().mean()),
            "n_unique": int(s.nunique(dropna=True)),
        }
        if kind == "numeric":
            d = s.dropna()
            row.update(
                min=float(d.min()) if len(d) else None,
                p50=float(d.median()) if len(d) else None,
                max=float(d.max()) if len(d) else None,
                mean=float(d.mean()) if len(d) else None,
                std=float(d.std()) if len(d) > 1 else None,
            )
        else:
            top = s.astype("string").value_counts(dropna=True).head(top_k)
            row["top_values"] = ", ".join(f"{k} ({v})" for k, v in top.items())
        rows.append(row)
    return pd.DataFrame(rows)


def warnings_for(df: pd.DataFrame) -> list[str]:
    """Heuristic red flags worth a human look before training."""
    out = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        miss = s.isna().mean()
        if miss > 0.3:
            out.append(f"{col}: {miss:.0%} missing")
        if s.nunique(dropna=True) <= 1:
            out.append(f"{col}: constant column")
        elif column_kind(s) == "categorical" and s.nunique() > 0.9 * n and n > 50:
            out.append(f"{col}: near-unique categorical (identifier? leaks?)")
    dup = df.duplicated().sum()
    if dup:
        out.append(f"{dup} duplicate rows")
    return out
