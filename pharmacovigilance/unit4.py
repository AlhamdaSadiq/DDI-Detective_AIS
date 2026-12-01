from __future__ import annotations

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit

from .common import PROC_DIR, FIG_DIR, add_disproportionality_metrics


MEM_DTYPE = np.dtype([
    ("case_id", "i8"),
    ("drug",    "i4"),
    ("event",   "i4"),
    ("serious", "b1"),
])


def _load_long():
    p = PROC_DIR / "unit1_long_table.csv"
    if not p.exists():
        raise SystemExit("Run python -m pharmacovigilance.unit1 first.")
    return pd.read_csv(p)


def _build_memmap(long_df, multiplier=250):
    path = PROC_DIR / "polypharmacy.dat"
    drug_codes, drug_labels = pd.factorize(long_df["drug_name_norm"])
    event_codes, event_labels = pd.factorize(long_df["event_term"])
    case_codes, case_labels = pd.factorize(long_df["case_id"])
    serious = long_df["serious"].astype("int8").to_numpy()
    base_len = len(long_df)
    n_records = base_len * multiplier

    mm = np.memmap(path, dtype=MEM_DTYPE, mode="w+", shape=(n_records,))
    for k in range(multiplier):
        s = k * base_len
        e = s + base_len
        mm["case_id"][s:e] = case_codes + (k + 1) * 10_000_000
        mm["drug"][s:e]    = drug_codes.astype("int32")
        mm["event"][s:e]   = event_codes.astype("int32")
        mm["serious"][s:e] = serious
    mm.flush()
    del mm

    meta = {
        "path": str(path),
        "n_records": int(n_records),
        "multiplier": int(multiplier),
        "n_cases": int(len(case_labels) * multiplier),
        "n_drugs": int(len(drug_labels)),
        "n_events": int(len(event_labels)),
        "drug_labels": [str(x) for x in drug_labels],
        "event_labels": [str(x) for x in event_labels],
    }
    (PROC_DIR / "unit4_memmap_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def _observed_from_memmap(mm, n_drugs, n_events, chunk=200_000):
    counts = np.zeros(n_drugs * n_events, dtype=np.int64)
    n = len(mm)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        drugs  = mm["drug"][start:end].astype(np.int64)
        events = mm["event"][start:end].astype(np.int64)
        flat = drugs * n_events + events
        counts += np.bincount(flat, minlength=n_drugs * n_events)
    return counts.reshape(n_drugs, n_events).astype(np.float64)


@njit(cache=True)
def _perm_kernel(drug_codes, event_codes, n_drugs, n_events, n_perm, seed):
    np.random.seed(seed)
    shuffled = event_codes.copy()
    null_max = np.zeros(n_perm)
    null_all = np.zeros((n_perm, n_drugs, n_events))
    n = drug_codes.shape[0]
    for p in range(n_perm):
        np.random.shuffle(shuffled)
        mat = np.zeros((n_drugs, n_events))
        for i in range(n):
            mat[drug_codes[i], shuffled[i]] += 1.0
        null_all[p] = mat
        null_max[p] = mat.max()
    return null_max, null_all


def _bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float).ravel()
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q_out = np.empty_like(q)
    q_out[order] = q
    return q_out


def _volcano_plot(df, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    sig = df["signal_flag"].to_numpy()
    x = np.log2(df["PRR"].clip(lower=1e-9).to_numpy())
    y = -np.log10(df["q_value"].clip(lower=1e-12).to_numpy())
    ax.scatter(x[~sig], y[~sig], alpha=0.35, s=20, label="not signal")
    ax.scatter(x[sig], y[sig], alpha=0.85, s=35, color="crimson", label="signal")
    ax.axhline(-np.log10(0.05), color="grey", linestyle="--", linewidth=1)
    ax.axvline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("log2(PRR)")
    ax.set_ylabel("-log10(q)")
    ax.set_title("Volcano plot — DDI signal detection")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _signal_chart(df, path, top_n=20):
    top = df[df["a"] >= 3].nlargest(top_n, "PRR").copy()
    top["label"] = top["drug"] + " / " + top["event"]
    yerr = np.array([
        (top["ROR"] - top["ROR_CI_low"]).clip(lower=0),
        (top["ROR_CI_high"] - top["ROR"]).clip(lower=0),
    ])
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top["label"], top["ROR"], xerr=yerr,
            color="steelblue", ecolor="black", capsize=3)
    ax.axvline(1, color="grey", linestyle="--")
    ax.set_xlabel("ROR (95% CI)")
    ax.set_title(f"Top {top_n} drug-event signals by ROR")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _self_test(meta, observed, null_max, df, vol_path, sig_path):
    assert meta["n_records"] > 1_000_000, "memmap must hold millions of records"
    assert np.isfinite(null_max).all(), "null distribution contains NaN/inf"
    assert float(null_max.std()) > 0.0, "null distribution is degenerate"
    assert float(observed.max()) > 0.0, "observed matrix is empty"
    assert df["q_value"].between(0.0, 1.0).all(), "q values outside [0,1]"
    assert int(df["signal_flag"].sum()) > 0, "no signals after permutation FDR"
    assert vol_path.exists(), "volcano plot not written"
    assert sig_path.exists(), "signal chart not written"
    print("[self-test] all Unit IV invariants passed")


def main():
    ap = argparse.ArgumentParser(description="Unit IV")
    ap.add_argument("--multiplier", type=int, default=250)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    long_df = _load_long()
    meta = _build_memmap(long_df, multiplier=args.multiplier)
    n_drugs, n_events = meta["n_drugs"], meta["n_events"]

    mm = np.memmap(meta["path"], dtype=MEM_DTYPE, mode="r",
                   shape=(meta["n_records"],))
    observed = _observed_from_memmap(mm, n_drugs, n_events)
    drug_arr = np.asarray(mm["drug"], dtype=np.int32)
    event_arr = np.asarray(mm["event"], dtype=np.int32)
    del mm

    t0 = time.perf_counter()
    null_max, null_all = _perm_kernel(
        drug_arr, event_arr, n_drugs, n_events, args.n_perm, args.seed
    )
    perm_time = time.perf_counter() - t0

    obs_flat = observed.ravel()
    p_flat = np.zeros_like(obs_flat)
    for p_idx in range(args.n_perm):
        p_flat += (null_all[p_idx].ravel() >= obs_flat).astype(float)
    p_flat = (p_flat + 1.0) / (args.n_perm + 1.0)
    q_flat = _bh_fdr(p_flat)

    N_drug = observed.sum(axis=1)
    N_event = observed.sum(axis=0)
    N_total = int(observed.sum())

    pairs = pd.DataFrame({
        "drug_idx": np.repeat(np.arange(n_drugs), n_events),
        "event_idx": np.tile(np.arange(n_events), n_drugs),
        "a": observed.ravel().astype(int),
    })
    pairs["N_drug"]  = N_drug[pairs["drug_idx"]].astype(int)
    pairs["N_event"] = N_event[pairs["event_idx"]].astype(int)
    pairs["b"] = pairs["N_drug"]  - pairs["a"]
    pairs["c"] = pairs["N_event"] - pairs["a"]
    pairs["d"] = N_total - pairs["N_drug"] - pairs["N_event"] + pairs["a"]

    pairs = add_disproportionality_metrics(pairs)
    pairs["p_value"] = p_flat
    pairs["q_value"] = q_flat
    pairs["drug"]  = [meta["drug_labels"][i] for i in pairs["drug_idx"]]
    pairs["event"] = [meta["event_labels"][i] for i in pairs["event_idx"]]
    pairs["signal_flag"] = (
        (pairs["a"] >= 3) & (pairs["PRR"] >= 2.0) & (pairs["q_value"] < 0.05)
    )
    pairs = pairs.sort_values("q_value").reset_index(drop=True)

    vol_path = FIG_DIR / "unit4_volcano.png"
    sig_path = FIG_DIR / "unit4_signal_chart.png"
    _volcano_plot(pairs, vol_path)
    _signal_chart(pairs, sig_path)

    _self_test(meta, observed, null_max, pairs, vol_path, sig_path)

    pairs.to_csv(PROC_DIR / "unit4_pairs.csv", index=False)

    top_cols = ["drug", "event", "a", "PRR", "ROR",
                "ROR_CI_low", "ROR_CI_high", "p_value", "q_value"]
    top10 = pairs[pairs["a"] >= 3].nlargest(10, "PRR")[top_cols].round(4)

    summary = {
        "n_records": int(meta["n_records"]),
        "n_cases": int(meta["n_cases"]),
        "n_drugs": int(n_drugs),
        "n_events": int(n_events),
        "n_pairs": int(len(pairs)),
        "n_signals": int(pairs["signal_flag"].sum()),
        "n_perm": int(args.n_perm),
        "permutation_time_sec": float(perm_time),
        "null_max_mean": float(null_max.mean()),
        "null_max_95pct": float(np.percentile(null_max, 95)),
        "observed_max": float(observed.max()),
        "top_10_signals": top10.to_dict(orient="records"),
    }
    (PROC_DIR / "unit4_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nMemmap: {meta['n_records']:,} records   file: {meta['path'].split('/')[-1]}")
    print(f"Drugs: {n_drugs}   Events: {n_events}   Pairs: {len(pairs)}")
    print(f"Permutations: {args.n_perm}   Time: {perm_time:.2f}s")
    print(f"Signals after FDR control: {int(pairs['signal_flag'].sum())}")
    print(f"Plots: {vol_path.name}   {sig_path.name}")
    print("\nTop 10 signals:")
    print(top10.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nArtifacts -> {PROC_DIR}")


if __name__ == "__main__":
    main()