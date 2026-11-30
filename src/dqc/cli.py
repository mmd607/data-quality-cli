"""dqc: data quality checks for ML pipelines.

Exit codes: 0 = all good, 1 = checks failed / drift alert, 2 = usage or input error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .drift import column_drift, domain_classifier
from .profile import profile, warnings_for
from .rules import RulesError, infer_rules, validate


def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def _print(df: pd.DataFrame) -> None:
    with pd.option_context("display.max_columns", None, "display.width", 200, "display.max_colwidth", 60):
        print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def cmd_profile(args) -> int:
    df = read_table(args.data)
    print(f"{args.data}: {len(df)} rows x {df.shape[1]} columns\n")
    _print(profile(df))
    warns = warnings_for(df)
    if warns:
        print("\nWarnings:")
        for w in warns:
            print(f"  - {w}")
    return 0


def cmd_infer(args) -> int:
    rules = infer_rules(read_table(args.data))
    text = json.dumps(rules, indent=2)
    if args.out:
        Path(args.out).write_text(text)
        print(f"Wrote draft rules for {len(rules['columns'])} columns to {args.out}. Review before use.")
    else:
        print(text)
    return 0


def cmd_validate(args) -> int:
    df = read_table(args.data)
    rules = json.loads(Path(args.rules).read_text())
    findings = validate(df, rules)
    failed = [f for f in findings if not f.passed]
    for f in findings:
        if f.passed and not args.verbose:
            continue
        print(f"[{'PASS' if f.passed else 'FAIL'}] {f.column:20s} {f.rule:14s} {f.detail}")
    print(f"\n{len(findings) - len(failed)}/{len(findings)} checks passed")
    if args.json:
        Path(args.json).write_text(json.dumps([f.as_dict() for f in findings], indent=2))
    return 1 if failed else 0


def cmd_drift(args) -> int:
    ref, cur = read_table(args.reference), read_table(args.current)
    cols = column_drift(ref, cur, alpha=args.alpha)
    print(f"Per-column drift (PSI warn >= 0.1, alert >= 0.25; tests at alpha={args.alpha}):")
    show = cols if args.all else cols[~cols["level"].isin(["ok"])]
    _print(show.drop(columns=[c for c in ("ref_mean", "cur_mean") if c in show]) if len(show) else pd.DataFrame({"result": ["no drifted columns"]}))
    dom = domain_classifier(ref, cur)
    print(f"\nDomain classifier ROC-AUC = {dom['auc']:.3f}  (0.5 = indistinguishable)")
    print("  most discriminative:", ", ".join(f"{k} ({v:.3f})" for k, v in dom["top_features"].items()))
    if args.json:
        Path(args.json).write_text(json.dumps({"columns": cols.to_dict(orient="records"), "domain_classifier": dom}, indent=2, default=str))
    alert = (cols["level"] == "alert").any() or dom["auc"] >= args.auc_alert
    return 1 if alert else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="dqc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("profile", help="column statistics and red flags")
    p.add_argument("data")
    p.set_defaults(fn=cmd_profile)

    p = sub.add_parser("infer-rules", help="draft validation rules from a trusted dataset")
    p.add_argument("data")
    p.add_argument("-o", "--out")
    p.set_defaults(fn=cmd_infer)

    p = sub.add_parser("validate", help="check a dataset against a rules file")
    p.add_argument("data")
    p.add_argument("--rules", required=True)
    p.add_argument("-v", "--verbose", action="store_true", help="also print passing checks")
    p.add_argument("--json", help="write findings as JSON")
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("drift", help="compare current data to a reference")
    p.add_argument("reference")
    p.add_argument("current")
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--auc-alert", type=float, default=0.75)
    p.add_argument("--all", action="store_true", help="show non-drifted columns too")
    p.add_argument("--json")
    p.set_defaults(fn=cmd_drift)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (FileNotFoundError, RulesError, json.JSONDecodeError, pd.errors.ParserError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
