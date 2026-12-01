# Pharmacovigilance DDI Signal Mining Engine

End-to-end FAERS-style DDI pipeline: OOP parser + PRR/ROR (Unit I), Patsy Poisson GLM + sklearn classifier (Unit II), `reduceat` cubes + Numba EBGM ufunc (Unit III), memmap + `@njit` permutation FDR + plots (Unit IV), PySpark Parquet/broadcast + embedding DDI model + `.whl` (Unit V).

**Run all:** `pip install -r requirements.txt && for u in 1 2 3 4 5; do python -m pharmacovigilance.unit$u; done`

**Artifacts:** `data/processed/` (CSV/JSON/Parquet), `figures/` (volcano + signal chart), `dist/pharmacovigilance-0.1.0-py3-none-any.whl`.


Name: Alhamda Iqbal Sadiq
