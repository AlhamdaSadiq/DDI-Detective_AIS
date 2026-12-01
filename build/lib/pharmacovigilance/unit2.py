from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import PROC_DIR


def _load_long():
    p = PROC_DIR / "unit1_long_table.csv"
    if not p.exists():
        raise SystemExit("Run python -m pharmacovigilance.unit1 first.")
    return pd.read_csv(p, parse_dates=["report_date"])


def _prepare_context(long_df):
    case_drugs = long_df.groupby("case_id")["drug_name_norm"].apply(set)
    event_mat = (long_df.assign(value=1)
                 .pivot_table(index="case_id", columns="event_term",
                              values="value", aggfunc="max", fill_value=0))
    event_mat = event_mat.reindex(case_drugs.index, fill_value=0)
    return case_drugs, event_mat


def _candidate_pairs(case_drugs, min_both):
    counts = {}
    for drugs in case_drugs:
        drugs = sorted(drugs)
        for i in range(len(drugs)):
            for j in range(i + 1, len(drugs)):
                key = (drugs[i], drugs[j])
                counts[key] = counts.get(key, 0) + 1
    return [(a, b) for (a, b), c in counts.items() if c >= min_both]


def _pair_event_table(case_drugs, event_mat, drug_a, drug_b):
    has_a = case_drugs.apply(lambda d: drug_a in d).astype(int)
    has_b = case_drugs.apply(lambda d: drug_b in d).astype(int)
    rows = []
    for event in event_mat.columns:
        has_e = event_mat[event].astype(int)
        for a_val in (0, 1):
            for b_val in (0, 1):
                mask = (has_a == a_val) & (has_b == b_val) & (has_e == 1)
                rows.append({"event": event, "has_A": a_val,
                             "has_B": b_val, "count": int(mask.sum())})
    return pd.DataFrame(rows), int((has_a & has_b).sum())


def _fit_pair_interaction(case_drugs, event_mat, drug_a, drug_b):
    table, n_both = _pair_event_table(case_drugs, event_mat, drug_a, drug_b)
    formula = "count ~ C(event) + has_A + has_B + has_A:has_B"
    try:
        m = smf.glm(formula=formula, data=table,
                    family=sm.families.Poisson()).fit()
        coef = float(m.params["has_A:has_B"])
        ci = m.conf_int().loc["has_A:has_B"]
        pval = float(m.pvalues["has_A:has_B"])
    except Exception:
        return None
    return {
        "drug_A": drug_a, "drug_B": drug_b, "n_both": int(n_both),
        "interaction_coef": coef,
        "ci_low": float(ci.iloc[0]), "ci_high": float(ci.iloc[1]),
        "p_value": pval,
    }


def _build_case_matrix(long_df):
    cases = long_df.groupby("case_id").agg(serious=("serious", "max"))
    drug_mat = (long_df.pivot_table(index="case_id", columns="drug_name_norm",
                                    values="serious", aggfunc="size",
                                    fill_value=0) > 0).astype(int)
    drug_mat.columns = [f"drug_{c}" for c in drug_mat.columns]
    X = cases.join(drug_mat).fillna(0)
    X["n_drugs"] = drug_mat.sum(axis=1)
    y = X.pop("serious").astype(int)
    return X, y


def _train_classifier(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X.values, y.values, test_size=0.25, random_state=42, stratify=y.values)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    pipe.fit(X_tr, y_tr)
    y_prob = pipe.predict_proba(X_te)[:, 1]
    y_pred = pipe.predict(X_te)
    return pipe, {
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "n_features": int(X.shape[1]),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y_te, y_prob)),
        "average_precision": float(average_precision_score(y_te, y_prob)),
        "confusion_matrix": confusion_matrix(y_te, y_pred).tolist(),
    }


def _self_test(pair_df, metrics):
    assert len(pair_df) > 0, "no pair interaction models fitted"
    assert pair_df["interaction_coef"].notna().all(), "coefficients contain NaN"
    assert np.isfinite(pair_df["interaction_coef"]).all(), "non-finite coefficients"
    assert (pair_df["ci_low"] <= pair_df["interaction_coef"]).all(), "CI low > coef"
    assert (pair_df["interaction_coef"] <= pair_df["ci_high"]).all(), "coef > CI high"
    assert (pair_df["p_value"] >= 0).all() and (pair_df["p_value"] <= 1).all(), "p outside [0,1]"
    assert 0.5 < metrics["roc_auc"] < 1.0, f"ROC-AUC {metrics['roc_auc']:.3f} not in (0.5, 1.0)"
    assert metrics["average_precision"] > metrics["positive_rate"], "AP must beat class prior"
    print("[self-test] all Unit II invariants passed")


def main():
    ap = argparse.ArgumentParser(description="Unit II")
    ap.parse_args()

    long_df = _load_long()
    case_drugs, event_mat = _prepare_context(long_df)

    pairs = _candidate_pairs(case_drugs, min_both=15)
    if not pairs:
        raise SystemExit("No drug pairs with >=15 co-reports; lower min_both.")

    results = []
    for drug_a, drug_b in pairs:
        r = _fit_pair_interaction(case_drugs, event_mat, drug_a, drug_b)
        if r is not None:
            results.append(r)
    pair_df = pd.DataFrame(results)
    if pair_df.empty:
        raise SystemExit("All interaction models failed to fit.")

    pair_df = pair_df.sort_values("interaction_coef", ascending=False).reset_index(drop=True)
    pair_df["significant"] = pair_df["p_value"] < 0.05
    pair_df.to_csv(PROC_DIR / "unit2_interaction_ci.csv", index=False)

    best = pair_df.iloc[0]
    table, _ = _pair_event_table(case_drugs, event_mat,
                                 best["drug_A"], best["drug_B"])
    m = smf.glm("count ~ C(event) + has_A + has_B + has_A:has_B",
                data=table, family=sm.families.Poisson()).fit()
    summary_lines = [
        "Formula: count ~ C(event) + has_A + has_B + has_A:has_B",
        f"Top pair: {best['drug_A']} x {best['drug_B']}",
        f"Candidate pairs modelled: {len(pair_df)}",
        f"Significant interactions (p<0.05): {int(pair_df['significant'].sum())}",
        "",
        str(m.summary()),
    ]
    (PROC_DIR / "unit2_glm_summary.txt").write_text("\n".join(summary_lines))

    X, y = _build_case_matrix(long_df)
    _, metrics = _train_classifier(X, y)
    (PROC_DIR / "unit2_classifier_metrics.json").write_text(
        json.dumps(metrics, indent=2))

    _self_test(pair_df, metrics)

    print(f"\nPair models fitted: {len(pair_df)}")
    print(f"Significant interactions (p<0.05): {int(pair_df['significant'].sum())}")
    print("\nTop 10 drug pairs by interaction coefficient:")
    print(pair_df.head(10)[
        ["drug_A", "drug_B", "n_both", "interaction_coef",
         "ci_low", "ci_high", "p_value", "significant"]
    ].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nClassifier ROC-AUC: {metrics['roc_auc']:.4f}   "
          f"Average precision: {metrics['average_precision']:.4f}   "
          f"Test n: {metrics['n_test']}")
    print(f"Artifacts -> {PROC_DIR}")


if __name__ == "__main__":
    main()