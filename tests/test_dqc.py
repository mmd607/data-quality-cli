import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dqc.cli import main
from dqc.drift import categorical_drift, column_drift, domain_classifier, numeric_drift, psi
from dqc.profile import profile, warnings_for
from dqc.rules import RulesError, infer_rules, validate

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from make_example_data import make  # noqa: E402


@pytest.fixture(scope="module")
def ref():
    return make(3000, 1, drifted=False)


@pytest.fixture(scope="module")
def cur():
    return make(3000, 2, drifted=True)


def test_psi_zero_for_identical():
    f = np.array([0.2, 0.3, 0.5])
    assert psi(f, f) == pytest.approx(0)
    assert psi(f, np.array([0.5, 0.3, 0.2])) > 0.25


def test_profile_and_warnings():
    df = pd.DataFrame({"a": [1, 2, None, None], "b": ["x"] * 4})
    p = profile(df).set_index("column")
    assert p.loc["a", "missing_frac"] == 0.5 and p.loc["a", "kind"] == "numeric"
    w = " ".join(warnings_for(df))
    assert "a: 50% missing" in w and "b: constant column" in w


def test_infer_then_validate_reference_passes(ref):
    rules = infer_rules(ref)
    assert rules["columns"]["channel"]["allowed"] == ["branch", "phone", "web"]
    assert rules["columns"]["application_id"]["unique"] is True
    assert all(f.passed for f in validate(ref, rules))


def test_validate_catches_drifted_problems(ref, cur):
    failed = {(f.column, f.rule) for f in validate(cur, infer_rules(ref)) if not f.passed}
    assert ("channel", "allowed") in failed
    assert ("age", "range") in failed
    assert ("age", "max_missing") in failed


def test_validate_missing_column_and_unknown_rule():
    df = pd.DataFrame({"a": [1]})
    f = validate(df, {"columns": {"b": {"required": True}}})
    assert not f[0].passed
    with pytest.raises(RulesError):
        validate(df, {"columns": {"a": {"bogus": 1}}})


def test_regex_rule():
    df = pd.DataFrame({"email": ["a@b.c", "bad"]})
    (f,) = validate(df, {"columns": {"email": {"regex": r"[^@]+@[^@]+"}}})
    assert not f.passed and "1 value" in f.detail


def test_numeric_and_categorical_drift(ref, cur):
    assert numeric_drift(ref["income"], ref["income"])["psi"] < 0.01
    assert numeric_drift(ref["income"], cur["income"])["p_value"] < 1e-6
    c = categorical_drift(ref["channel"], cur["channel"])
    assert "partner_api" in c["new_categories"] and c["psi"] > 0.25


def test_column_drift_ranks_alerts_first(ref, cur):
    d = column_drift(ref, cur)
    assert d.iloc[0]["level"] == "alert"
    assert d.set_index("column").loc["employment_years", "level"] == "ok"


def test_identifier_columns_are_skipped(ref, cur):
    d = column_drift(ref, cur).set_index("column")
    assert d.loc["application_id", "level"] == "skipped"
    assert domain_classifier(ref, cur)["auc"] > 0.75  # does not crash on the ID column


def test_domain_classifier(ref, cur):
    same = domain_classifier(ref.drop(columns="application_id").iloc[:1500], ref.drop(columns="application_id").iloc[1500:])
    diff = domain_classifier(ref.drop(columns="application_id"), cur.drop(columns="application_id"))
    assert same["auc"] < 0.6
    assert diff["auc"] > 0.75


def test_cli_exit_codes(tmp_path, ref, cur):
    r, c = tmp_path / "ref.csv", tmp_path / "cur.csv"
    ref.drop(columns="application_id").to_csv(r, index=False)
    cur.drop(columns="application_id").to_csv(c, index=False)
    rules = tmp_path / "rules.json"
    assert main(["profile", str(r)]) == 0
    assert main(["infer-rules", str(r), "-o", str(rules)]) == 0
    assert main(["validate", str(r), "--rules", str(rules)]) == 0
    assert main(["validate", str(c), "--rules", str(rules), "--json", str(tmp_path / "f.json")]) == 1
    assert json.loads((tmp_path / "f.json").read_text())
    assert main(["drift", str(r), str(c)]) == 1
    assert main(["profile", str(tmp_path / "missing.csv")]) == 2
