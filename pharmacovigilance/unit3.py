from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from numba import vectorize, float64

from .common import PROC_DIR


def _load_long():
    p = PROC_DIR / "unit1_long_table.csv"
    if not p.exists():
        raise SystemExit("Run python -m pharmacovigilance.unit1 first.")
    return pd.read_csv(p)


def _encode(long_df):
    drug_codes, drug_labels = pd.factorize(long_df["drug_name_norm"])
    event_codes, event_labels = pd.factorize(long_df["event_term"])
    case_codes, case_labels = pd.factorize(long_df["case_id"])
    return (
        drug_codes.astype(np.int64),
        event_codes.astype(np.int64),
        case_codes.astype(np.int64),
        list(drug_labels),
        list(event_labels),
        list(case_labels),
    )


def _build_2d_via_reduceat(drug_codes, event_codes, n_drugs, n_events):
    flat = drug_codes * n_events + event_codes
    counts = np.ones(len(flat), dtype=np.int64)
    order = np.argsort(flat, kind="stable")
    flat_s = flat[order]
    counts_s = counts[order]
    bounds = np.concatenate(([0], np.flatnonzero(np.diff(flat_s) != 0) + 1))
    sums = np.add.reduceat(counts_s, bounds)
    dense = np.zeros(n_drugs * n_events, dtype=np.int64)
    dense[flat_s[bounds]] = sums
    return dense.reshape(n_drugs, n_events)


def _build_3d_via_broadcast(drug_codes, event_codes, case_codes,
                             n_drugs, n_events, n_cases):
    drug_presence = np.zeros((n_cases, n_drugs), dtype=np.int32)
    drug_presence[case_codes, drug_codes] = 1
    event_presence = np.zeros((n_cases, n_events), dtype=np.int32)
    event_presence[case_codes, event_codes] = 1
    cube = np.zeros((n_drugs, n_drugs, n_events), dtype=np.int64)
    for k in range(n_events):
        weighted = drug_presence * event_presence[:, k:k + 1]
        co = np.sum(weighted[:, :, None] * drug_presence[:, None, :], axis=0)
        cube[:, :, k] = co
    return cube


def _expected_matrix(m2):
    n_drug = m2.sum(axis=1, keepdims=True).astype(float)
    n_event = m2.sum(axis=0, keepdims=True).astype(float)
    n_total = float(m2.sum())
    if n_total <= 0:
        return np.zeros_like(m2, dtype=float)
    return (n_drug * n_event) / n_total


def _fit_prior(observed, expected):
    mask = (observed > 0) & (expected > 0)
    if mask.sum() < 10:
        return 0.5, 0.5
    ratios = observed[mask] / expected[mask]
    ratios = ratios[np.isfinite(ratios)]
    if len(ratios) > 50:
        hi = float(np.percentile(ratios, 99))
        if hi > 0:
            ratios = ratios[ratios <= hi]
    if len(ratios) < 10:
        return 0.5, 0.5
    mean_r = float(np.mean(ratios))
    var_r = float(np.var(ratios))
    if mean_r <= 0 or var_r <= 1e-12:
        return 0.5, 0.5
    beta = mean_r / var_r
    alpha = mean_r * beta
    alpha = float(np.clip(alpha, 0.1, 10.0))
    beta = float(np.clip(beta, 0.1, 10.0))
    return alpha, beta


@vectorize([float64(float64, float64, float64, float64)], target="cpu")
def ebgm_ufunc(observed, expected, alpha_prior, beta_prior):
    if expected <= 0.0 or observed < 0.0 or alpha_prior <= 0.0 or beta_prior <= 0.0:
        return np.nan
    return (alpha_prior + observed) / (beta_prior + expected)


def _python_ebgm(observed, expected, alpha, beta):
    result = np.empty_like(observed, dtype=float)
    for i in range(len(observed)):
        o = float(observed[i])
        e = float(expected[i])
        if e <= 0.0 or o < 0.0:
            result[i] = np.nan
        else:
            result[i] = (alpha + o) / (beta + e)
    return result


def _self_test(m2, cube, drug_labels, event_labels, long_df, ebgm_values):
    assert m2.shape == (len(drug_labels), len(event_labels))
    assert cube.shape == (len(drug_labels), len(drug_labels), len(event_labels))
    assert np.allclose(cube, cube.transpose(1, 0, 2)), "cube not symmetric"
    assert callable(ebgm_ufunc), "ebgm_ufunc is not callable"
    assert hasattr(ebgm_ufunc, "nin") and hasattr(ebgm_ufunc, "nout"), \
        "ebgm_ufunc does not expose ufunc protocol (nin/nout)"
    assert ebgm_ufunc.nin == 4, f"expected 4 inputs, got {ebgm_ufunc.nin}"
    assert ebgm_ufunc.nout == 1, f"expected 1 output, got {ebgm_ufunc.nout}"
    broadcast_test = ebgm_ufunc(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([[10.0, 20.0], [30.0, 40.0]]),
        0.5, 0.5,
    )
    assert broadcast_test.shape == (2, 2), "ebgm_ufunc does not broadcast"
    pivot = (long_df.groupby(["drug_name_norm", "event_term"])
             .size().unstack(fill_value=0)
             .reindex(index=drug_labels, columns=event_labels, fill_value=0))
    assert np.array_equal(m2, pivot.values), "2D matrix mismatch vs pandas"
    assert np.isfinite(ebgm_values).any(), "no finite EBGM values"
    print("[self-test] all Unit III invariants passed")


def main():
    ap = argparse.ArgumentParser(description="Unit III")
    ap.parse_args()

    long_df = _load_long()
    drug_codes, event_codes, case_codes, drug_labels, event_labels, case_labels = _encode(long_df)
    n_drugs = len(drug_labels)
    n_events = len(event_labels)
    n_cases = len(case_labels)

    m2 = _build_2d_via_reduceat(drug_codes, event_codes, n_drugs, n_events)
    cube = _build_3d_via_broadcast(drug_codes, event_codes, case_codes,
                                    n_drugs, n_events, n_cases)
    e2 = _expected_matrix(m2)
    alpha, beta = _fit_prior(m2.astype(float), e2)

    m2_flat = m2.ravel().astype(float)
    e2_flat = e2.ravel().astype(float)

    repeat = 200
    big_obs = np.tile(m2_flat, repeat)
    big_exp = np.tile(e2_flat, repeat)

    start = time.perf_counter()
    _ = _python_ebgm(big_obs, big_exp, alpha, beta)
    loop_time = time.perf_counter() - start

    _ = ebgm_ufunc(np.array([1.0]), np.array([1.0]), 0.5, 0.5)
    start = time.perf_counter()
    _ = ebgm_ufunc(big_obs, big_exp, alpha, beta)
    vec_time = time.perf_counter() - start

    ebgm_values = ebgm_ufunc(m2_flat, e2_flat, alpha, beta).reshape(n_drugs, n_events)

    _self_test(m2, cube, drug_labels, event_labels, long_df, ebgm_values)

    ebgm_df = (pd.DataFrame({
        "drug": np.repeat(drug_labels, n_events),
        "event": np.tile(event_labels, n_drugs),
        "observed": m2.ravel(),
        "expected": e2.ravel(),
        "EBGM": ebgm_values.ravel(),
    }).sort_values("EBGM", ascending=False).reset_index(drop=True))
    ebgm_df.to_csv(PROC_DIR / "unit3_ebgm.csv", index=False)

    summary = {
        "n_drugs": int(n_drugs),
        "n_events": int(n_events),
        "n_cases": int(n_cases),
        "matrix_shape": list(m2.shape),
        "cube_shape": list(cube.shape),
        "cube_total": int(cube.sum()),
        "prior_alpha": float(alpha),
        "prior_beta": float(beta),
        "benchmark": {
            "n_elements": int(len(big_obs)),
            "python_loop_sec": float(loop_time),
            "ufunc_sec": float(vec_time),
            "speedup": float(loop_time / vec_time) if vec_time > 0 else None,
        },
        "is_numpy_ufunc": bool(getattr(ebgm_ufunc, "ufunc", None) is not None
                               and isinstance(ebgm_ufunc.ufunc, np.ufunc)),
        "is_ufunc_like": bool(hasattr(ebgm_ufunc, "nin")),
        "ufunc_type": type(ebgm_ufunc).__name__,
        "top_10_ebgm": ebgm_df.head(10).round(4).to_dict(orient="records"),
    }
    (PROC_DIR / "unit3_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n2D matrix shape: {m2.shape}   cube shape: {cube.shape}")
    print(f"Prior (alpha, beta): ({alpha:.4f}, {beta:.4f})")
    print(f"Benchmark ({len(big_obs):,} elements): python loop {loop_time*1000:.2f} ms   "
          f"ufunc {vec_time*1000:.2f} ms   speedup {loop_time/vec_time:.1f}x")
    print(f"ebgm_ufunc type: {type(ebgm_ufunc).__name__}   "
          f"nin={ebgm_ufunc.nin}  nout={ebgm_ufunc.nout}   "
          f"is_ufunc_like: {hasattr(ebgm_ufunc, 'nin')}")
    print("\nTop 10 by EBGM:")
    print(ebgm_df.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nArtifacts -> {PROC_DIR}")


if __name__ == "__main__":
    main()