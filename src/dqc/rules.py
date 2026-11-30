"""Declarative validation rules and rule inference from a reference dataset.

Rules file (JSON):
{
  "row_count": {"min": 100},
  "columns": {
    "age":    {"required": true, "max_missing": 0.0, "min": 0, "max": 120},
    "email":  {"regex": "^[^@]+@[^@]+$", "unique": true},
    "plan":   {"allowed": ["basic", "pro"]}
  }
}
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .profile import column_kind

KNOWN_KEYS = {"required", "max_missing", "min", "max", "allowed", "regex", "unique"}


@dataclass
class Finding:
    column: str
    rule: str
    passed: bool
    detail: str

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class RulesError(ValueError):
    pass


def validate(df: pd.DataFrame, rules: dict) -> list[Finding]:
    findings: list[Finding] = []
    rc = rules.get("row_count", {})
    if "min" in rc:
        findings.append(Finding("*", "row_count.min", len(df) >= rc["min"], f"{len(df)} rows (min {rc['min']})"))
    if "max" in rc:
        findings.append(Finding("*", "row_count.max", len(df) <= rc["max"], f"{len(df)} rows (max {rc['max']})"))

    for col, spec in rules.get("columns", {}).items():
        unknown = set(spec) - KNOWN_KEYS
        if unknown:
            raise RulesError(f"{col}: unknown rule(s) {sorted(unknown)}")
        if col not in df.columns:
            if spec.get("required", True):
                findings.append(Finding(col, "required", False, "column missing"))
            continue
        s = df[col]
        nonnull = s.dropna()
        if "max_missing" in spec:
            frac = float(s.isna().mean())
            findings.append(Finding(col, "max_missing", frac <= spec["max_missing"], f"{frac:.2%} missing (max {spec['max_missing']:.2%})"))
        if "min" in spec or "max" in spec:
            num = pd.to_numeric(nonnull, errors="coerce")
            bad_type = int(num.isna().sum())
            lo, hi = spec.get("min", float("-inf")), spec.get("max", float("inf"))
            out = int(((num < lo) | (num > hi)).sum())
            findings.append(Finding(col, "range", out == 0 and bad_type == 0, f"{out} out of [{lo}, {hi}], {bad_type} non-numeric"))
        if "allowed" in spec:
            allowed = set(map(str, spec["allowed"]))
            bad = nonnull.astype(str)[~nonnull.astype(str).isin(allowed)]
            sample = ", ".join(map(str, bad.unique()[:3]))
            findings.append(Finding(col, "allowed", bad.empty, f"{len(bad)} unexpected value(s)" + (f": {sample}" if sample else "")))
        if "regex" in spec:
            ok = nonnull.astype(str).str.fullmatch(spec["regex"])
            findings.append(Finding(col, "regex", bool(ok.all()), f"{int((~ok).sum())} value(s) do not match"))
        if spec.get("unique"):
            dup = int(nonnull.duplicated().sum())
            findings.append(Finding(col, "unique", dup == 0, f"{dup} duplicate value(s)"))
    return findings


def infer_rules(df: pd.DataFrame, max_categories: int = 20, range_margin: float = 0.1) -> dict:
    """Draft rules from a trusted reference dataset. Review before committing them."""
    cols = {}
    for col in df.columns:
        s = df[col]
        spec: dict = {"required": True, "max_missing": round(min(1.0, float(s.isna().mean()) * 1.5 + 0.01), 4)}
        kind = column_kind(s)
        d = s.dropna()
        if kind == "numeric" and len(d):
            lo, hi = float(d.min()), float(d.max())
            pad = (hi - lo) * range_margin
            spec["min"], spec["max"] = round(lo - pad, 6), round(hi + pad, 6)
            if lo >= 0:
                spec["min"] = max(0.0, spec["min"])
        elif kind in ("categorical", "boolean") and 0 < d.nunique() <= max_categories:
            spec["allowed"] = sorted(map(str, d.unique()))
        if len(d) > 1 and d.is_unique and kind == "categorical":
            spec["unique"] = True
        cols[col] = spec
    return {"row_count": {"min": max(1, len(df) // 10)}, "columns": cols}
