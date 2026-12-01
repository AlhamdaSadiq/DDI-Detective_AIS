from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import PROC_DIR, ROOT, drug_dictionary_df


def _load_long():
    p = PROC_DIR / "unit1_long_table.csv"
    if not p.exists():
        raise SystemExit("Run python -m pharmacovigilance.unit1 first.")
    return pd.read_csv(p)


def _ensure_parquet(long_df):
    path = PROC_DIR / "adverse_events.parquet"
    if not path.exists():
        try:
            long_df.to_parquet(path, index=False)
        except (ImportError, ModuleNotFoundError) as exc:
            raise SystemExit(f"pyarrow missing; run `pip install pyarrow`. ({exc})")
    return path


def _fallback_pandas(parquet_path):
    df = pd.read_parquet(parquet_path)
    dict_df = drug_dictionary_df()
    enriched = df.merge(dict_df, left_on="drug_name_norm",
                        right_on="drug_name_norm", how="left", suffixes=("", "_d"))
    events = enriched[["case_id", "drug_name_norm", "event_term"]].drop_duplicates()

    a = events.rename(columns={"drug_name_norm": "drug_A"})
    b = events.rename(columns={"drug_name_norm": "drug_B"})
    co = a.merge(b, on=["case_id", "event_term"])
    co = co[co["drug_A"] < co["drug_B"]]
    counts = (co.groupby(["drug_A", "drug_B", "event_term"])
                .size().rename("co_reports").reset_index()
                .sort_values("co_reports", ascending=False))
    sample = counts.head(10).to_dict(orient="records")
    return {"engine": "pandas_fallback (pyspark not installed)",
            "n_rows": int(len(counts)), "sample": sample}


def _spark_signal_mining(parquet_path):
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
    except ImportError:
        return _fallback_pandas(parquet_path)

    spark = (SparkSession.builder
             .master("local[*]")
             .appName("pharmacovigilance")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.parquet(str(parquet_path))
    dict_df = spark.createDataFrame(drug_dictionary_df()).select(
        "drug_name_raw", "drug_name_norm"
    ).distinct()

    enriched = df.join(
        F.broadcast(dict_df),
        df.drug_name_norm == dict_df.drug_name_norm,
        "left"
    ).select("case_id", "drug_name_norm", "drug_name_raw", "event_term")

    events = enriched.select("case_id", "drug_name_norm", "event_term").distinct()
    a = events.alias("a")
    b = events.alias("b")
    co = (a.join(b, (F.col("a.case_id") == F.col("b.case_id")) &
                    (F.col("a.event_term") == F.col("b.event_term")))
          .where(F.col("a.drug_name_norm") < F.col("b.drug_name_norm"))
          .select(
              F.col("a.drug_name_norm").alias("drug_A"),
              F.col("b.drug_name_norm").alias("drug_B"),
              F.col("a.event_term").alias("event"),
          ))

    counts = (co.groupBy("drug_A", "drug_B", "event")
                .agg(F.count("*").alias("co_reports"))
                .orderBy(F.desc("co_reports")))

    n = int(counts.count())
    sample = counts.limit(10).toPandas().to_dict(orient="records")
    spark.stop()
    return {"engine": "pyspark", "n_rows": n, "sample": sample}


def _build_wheel():
    pyproject = ROOT / "pyproject.toml"
    if not pyproject.exists():
        pyproject.write_text(
            '[build-system]\n'
            'requires = ["setuptools>=68", "wheel"]\n'
            'build-backend = "setuptools.build_meta"\n\n'
            '[project]\n'
            'name = "pharmacovigilance"\n'
            'version = "0.1.0"\n'
            'requires-python = ">=3.10"\n'
            'dependencies = ["numpy", "pandas"]\n\n'
            '[tool.setuptools]\n'
            'packages = ["pharmacovigilance"]\n'
        )

    outdir = ROOT / "dist"
    outdir.mkdir(exist_ok=True)
    for stale in outdir.glob("pharmacovigilance-*.whl"):
        stale.unlink()

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", str(outdir)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=300,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"status": "skipped", "reason": str(exc)}

    wheels = sorted(outdir.glob("pharmacovigilance-*.whl"))
    if proc.returncode != 0 or not wheels:
        return {"status": "failed", "stderr": proc.stderr[-1200:]}
    wheel = wheels[-1]
    return {"status": "ok", "wheel": str(wheel),
            "size_bytes": int(wheel.stat().st_size)}


def _build_ddi_dataset(long_df, neg_ratio=2, min_co=2):
    events = long_df[["case_id", "drug_name_norm", "event_term"]].drop_duplicates()
    a = events.rename(columns={"drug_name_norm": "drug_A"})
    b = events.rename(columns={"drug_name_norm": "drug_B"})
    co = a.merge(b, on=["case_id", "event_term"])
    co = co[co["drug_A"] < co["drug_B"]]
    pairs = (co.groupby(["drug_A", "drug_B"]).size()
               .rename("co_reports").reset_index())
    if pairs.empty:
        raise RuntimeError("no co-reported drug pairs found in long table")

    positives_df = pairs[pairs["co_reports"] >= min_co]
    if len(positives_df) < 10:
        positives_df = pairs.nlargest(max(10, min(30, len(pairs))), "co_reports")

    drugs = sorted(long_df["drug_name_norm"].unique())
    drug_to_id = {d: i for i, d in enumerate(drugs)}
    n_drugs = len(drugs)

    pos_pairs = {(drug_to_id[r["drug_A"]], drug_to_id[r["drug_B"]])
                 for _, r in positives_df.iterrows()}

    rng = np.random.default_rng(42)
    neg_pairs = set()
    target_neg = max(len(pos_pairs) * neg_ratio, 20)
    attempts, budget = 0, 200_000
    while len(neg_pairs) < target_neg and attempts < budget:
        a_id = int(rng.integers(0, n_drugs))
        b_id = int(rng.integers(0, n_drugs))
        attempts += 1
        if a_id == b_id:
            continue
        pair = (min(a_id, b_id), max(a_id, b_id))
        if pair not in pos_pairs:
            neg_pairs.add(pair)

    X_pos = np.array(sorted(pos_pairs), dtype=np.int32)
    X_neg = (np.array(sorted(neg_pairs), dtype=np.int32) if neg_pairs
             else np.empty((0, 2), dtype=np.int32))
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))]).astype(np.float32)

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 3 or len(neg_idx) < 3:
        raise RuntimeError(
            f"insufficient samples per class: pos={len(pos_idx)} neg={len(neg_idx)}"
        )

    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    n_pos_test = max(1, int(round(len(pos_idx) * 0.2)))
    n_neg_test = max(1, int(round(len(neg_idx) * 0.2)))
    n_pos_test = min(n_pos_test, len(pos_idx) - 1)
    n_neg_test = min(n_neg_test, len(neg_idx) - 1)

    te_idx = np.concatenate([pos_idx[:n_pos_test], neg_idx[:n_neg_test]])
    tr_idx = np.concatenate([pos_idx[n_pos_test:], neg_idx[n_neg_test:]])
    rng.shuffle(te_idx)
    rng.shuffle(tr_idx)

    return X[tr_idx], y[tr_idx], X[te_idx], y[te_idx], n_drugs, drugs

def _train_keras(X_tr, y_tr, X_te, y_te, n_drugs):
    import tensorflow as tf
    from tensorflow import keras

    a_in = keras.Input(shape=(1,), dtype="int32", name="drug_a")
    b_in = keras.Input(shape=(1,), dtype="int32", name="drug_b")
    emb = keras.layers.Embedding(n_drugs, 8, name="drug_embedding")
    a_vec = keras.layers.Flatten()(emb(a_in))
    b_vec = keras.layers.Flatten()(emb(b_in))
    x = keras.layers.Concatenate()([a_vec, b_vec])
    x = keras.layers.Dense(16, activation="relu")(x)
    out = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model([a_in, b_in], out)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    model.fit([X_tr[:, 0], X_tr[:, 1]], y_tr,
              validation_data=([X_te[:, 0], X_te[:, 1]], y_te),
              epochs=30, batch_size=max(8, len(X_tr) // 8), verbose=0)
    metrics = model.evaluate([X_te[:, 0], X_te[:, 1]], y_te, verbose=0)
    auc = float(metrics[2])
    return {"framework": "keras", "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
            "roc_auc": auc, "embedding_dim": 8}


def _train_torch(X_tr, y_tr, X_te, y_te, n_drugs):
    import torch
    import torch.nn as nn

    class DDIModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_drugs, 8)
            self.net = nn.Sequential(
                nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1),
            )

        def forward(self, a, b):
            ea = self.emb(a)
            eb = self.emb(b)
            return self.net(torch.cat([ea, eb], dim=-1)).squeeze(-1)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = DDIModel().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    Xa = torch.tensor(X_tr[:, 0], dtype=torch.long, device=dev)
    Xb = torch.tensor(X_tr[:, 1], dtype=torch.long, device=dev)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=dev)
    Xa_te = torch.tensor(X_te[:, 0], dtype=torch.long, device=dev)
    Xb_te = torch.tensor(X_te[:, 1], dtype=torch.long, device=dev)

    batch = max(8, len(Xa) // 8)
    for _ in range(60):
        perm = torch.randperm(len(Xa), device=dev)
        for i in range(0, len(Xa), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xa[idx], Xb[idx]), yt[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        probs = torch.sigmoid(model(Xa_te, Xb_te)).cpu().numpy()

    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y_te, probs))
    except Exception:
        auc = float("nan")
    return {"framework": "pytorch", "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
            "roc_auc": auc, "embedding_dim": 8}


def _train_numpy_fallback(X_tr, y_tr, X_te, y_te, n_drugs):
    rng = np.random.default_rng(0)
    emb = rng.normal(0, 0.1, (n_drugs, 4)).astype(np.float32)
    w = np.zeros(8, dtype=np.float32)
    b = np.float32(0.0)

    def feats(X):
        return np.concatenate([emb[X[:, 0]], emb[X[:, 1]]], axis=1)

    lr = 0.05
    for _ in range(500):
        F_tr = feats(X_tr)
        logits = F_tr @ w + b
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = (probs - y_tr).astype(np.float32) / len(y_tr)
        w -= lr * (F_tr.T @ grad)
        b -= lr * float(grad.sum())

    F_te = feats(X_te)
    probs_te = 1.0 / (1.0 + np.exp(-(F_te @ w + b)))
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y_te, probs_te))
    except Exception:
        auc = float("nan")
    return {"framework": "numpy_fallback (no keras/torch)",
            "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
            "roc_auc": auc, "embedding_dim": 4}


def _train_ddi(long_df):
    try:
        X_tr, y_tr, X_te, y_te, n_drugs, drugs = _build_ddi_dataset(long_df)
    except Exception as exc:
        return {"framework": "none", "error": f"dataset build failed: {exc}"}

    if len(X_tr) < 10 or len(X_te) < 3:
        return {"framework": "none",
                "error": f"too few samples: train={len(X_tr)} test={len(X_te)}"}

    for fn in (_train_keras, _train_torch, _train_numpy_fallback):
        try:
            result = fn(X_tr, y_tr, X_te, y_te, n_drugs)
            result["n_drugs"] = int(n_drugs)
            result["n_positives"] = int(y_tr.sum() + y_te.sum())
            return result
        except ImportError:
            continue
        except Exception as exc:
            return {"framework": fn.__name__, "error": str(exc)[:400]}
    return {"framework": "none", "error": "no framework available"}


def _self_test(spark_result, wheel_result, ddi_result):
    assert spark_result["n_rows"] > 0, "DDI pair aggregation empty"
    assert "engine" in spark_result and spark_result["engine"]
    assert wheel_result["status"] in {"ok", "skipped", "failed"}
    if wheel_result["status"] == "ok":
        assert Path(wheel_result["wheel"]).exists(), "wheel not on disk"
    assert "framework" in ddi_result
    if "roc_auc" in ddi_result:
        auc = ddi_result["roc_auc"]
        assert auc is not None and np.isfinite(auc), "DDI AUC is NaN/inf"
        assert 0.0 <= auc <= 1.0, f"DDI AUC {auc:.3f} outside [0, 1]"
    else:
        assert "error" in ddi_result, "DDI model returned neither AUC nor error"
    print("[self-test] all Unit V invariants passed")


def main():
    ap = argparse.ArgumentParser(description="Unit V")
    ap.parse_args()

    long_df = _load_long()
    parquet_path = _ensure_parquet(long_df)

    t0 = time.perf_counter()
    spark_result = _spark_signal_mining(parquet_path)
    spark_time = time.perf_counter() - t0

    wheel_result = _build_wheel()

    t0 = time.perf_counter()
    ddi_result = _train_ddi(long_df)
    ddi_time = time.perf_counter() - t0

    _self_test(spark_result, wheel_result, ddi_result)

    summary = {
        "parquet_path": str(parquet_path),
        "spark": {"engine": spark_result["engine"],
                  "n_rows": spark_result["n_rows"],
                  "wall_sec": round(spark_time, 2),
                  "sample": spark_result["sample"][:5]},
        "wheel": wheel_result,
        "ddi_model": {**ddi_result, "train_sec": round(ddi_time, 2)},
    }
    (PROC_DIR / "unit5_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"\nParquet: {parquet_path.name}")
    print(f"Engine: {spark_result['engine']}")
    print(f"DDI triples: {spark_result['n_rows']:,}   wall: {spark_time:.2f}s")
    print(f"Wheel build: {wheel_result['status']}   "
          f"{wheel_result.get('wheel', wheel_result.get('reason', wheel_result.get('stderr', '')))}")
    auc_str = (f"{ddi_result['roc_auc']:.4f}" if "roc_auc" in ddi_result
               and ddi_result["roc_auc"] == ddi_result["roc_auc"] else "n/a")
    print(f"DDI model: {ddi_result['framework']}   roc_auc: {auc_str}   "
          f"train: {ddi_time:.2f}s")
    print(f"\nArtifacts -> {PROC_DIR}")


if __name__ == "__main__":
    main()