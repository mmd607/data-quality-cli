# dqc: data quality checks before you train

`dqc` is a command-line gate for ML datasets. It answers three questions before a model is trained or retrained:

1. **What is in this file?** `dqc profile` shows column statistics and red flags: heavy missingness, constant columns, likely identifier or leakage columns, and duplicate rows.
2. **Does it follow the rules?** `dqc validate` checks a dataset against a JSON rules file: ranges, allowed values, regex, uniqueness, missing-value budget and row count. `dqc infer-rules` drafts those rules from a trusted dataset.
3. **Has the data drifted?** `dqc drift` compares current data to a reference with per-column tests (PSI, KS, chi-square) and a **domain classifier** that also catches multivariate shifts.

The exit codes are CI-friendly: `0` means pass, `1` means checks failed or drift was found, and `2` means a usage or input error.

```bash
pip install -e ".[dev]"
python examples/make_example_data.py          # reference.csv + drifted current.csv

dqc profile examples/reference.csv
dqc infer-rules examples/reference.csv -o rules.json
dqc validate examples/current.csv --rules rules.json --json findings.json
dqc drift examples/reference.csv examples/current.csv --json drift.json
```

## Example output

`validate` uses rules inferred from the reference month and checks the drifted month:

```
[FAIL] age                  max_missing    7.74% missing (max 2.26%)
[FAIL] age                  range          15 out of [16.2, 73.8], 0 non-numeric
[FAIL] channel              allowed        994 unexpected value(s): partner_api

10/13 checks passed            (exit code 1)
```

`drift`:

```
        column   level    psi            test  statistic    p_value new_categories
       channel   alert   2.47            chi2       1104 4.083e-239    partner_api
   loan_amount    warn 0.2487              ks     0.1994  2.454e-87
        income    warn 0.1491              ks     0.1528  2.558e-51
application_id skipped    NaN identifier-like

Domain classifier ROC-AUC = 0.928  (0.5 = indistinguishable)
  most discriminative: loan_amount (0.279), income (0.252), channel (0.097), ...
```

In the example data, the loan-to-income ratio changed. Each column moved only a little, so the per-column tests rate them as warnings. The domain classifier separates the two months easily (AUC 0.93) and ranks `loan_amount` and `income` as the drivers.

## How drift is measured

| Signal | Numeric columns | Categorical columns |
|---|---|---|
| PSI | 10 bins at reference quantiles | category frequencies |
| Hypothesis test | two-sample Kolmogorov–Smirnov | chi-square on counts |
| New values | n/a | categories unseen in the reference |

A column's level is **alert** when PSI ≥ 0.25. It is **warn** when PSI ≥ 0.1, or when the test is significant at `--alpha`. Large samples make even tiny shifts significant, so PSI (an effect size) sets the alert level and the p-value only raises a warning.

Identifier-like columns, meaning near-unique non-numeric values such as IDs, are reported as `skipped` and are not tested.

The **domain classifier** is gradient boosting trained to predict "reference or current?" on a 70/30 split. A ROC-AUC near 0.5 means the two datasets cannot be told apart. Permutation importance shows which columns carry the shift. `--auc-alert` (default 0.75) sets the exit-code threshold.

## Rules file

```json
{
  "row_count": {"min": 500},
  "columns": {
    "age":     {"required": true, "max_missing": 0.02, "min": 18, "max": 100},
    "channel": {"allowed": ["web", "branch", "phone"]},
    "email":   {"regex": "[^@]+@[^@]+", "unique": true}
  }
}
```

`infer-rules` pads numeric ranges by 10% and allows 1.5× the observed missing rate plus 1%. It only lists allowed values for columns with at most 20 categories. Unknown rule keys raise an error, so typos never pass silently.

## Tests

```bash
pytest
```

The tests cover PSI math, profiling flags, rule inference and validation, regex and uniqueness checks, per-column and multivariate drift on known-drifted data, identifier skipping, and CLI exit codes.

## License

MIT
