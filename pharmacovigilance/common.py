from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd


ROOT     = Path(__file__).resolve().parents[1]
DATA     = ROOT / "data"
RAW_DIR  = DATA / "raw"
PROC_DIR = DATA / "processed"
EXT_DIR  = DATA / "external"
FIG_DIR  = ROOT / "figures"
for _d in (RAW_DIR, PROC_DIR, EXT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_CSV = RAW_DIR / "faers_sample.csv"
RAW_XML = RAW_DIR / "faers_sample.xml"

SCHEMA = ["case_id", "drug_name_norm", "event_term",
          "serious", "report_date", "source"]


DRUG_DICTIONARY: Dict[str, str] = {
    
    "ASPIRIN": "ASPIRIN", "BAYER ASPIRIN": "ASPIRIN",
    "ACETYLSALICYLIC ACID": "ASPIRIN",
    
    "WARFARIN": "WARFARIN", "COUMADIN": "WARFARIN", "WARFARIN SODIUM": "WARFARIN",
    
    "IBUPROFEN": "IBUPROFEN", "ADVIL": "IBUPROFEN", "MOTRIN": "IBUPROFEN",
    
    "ACETAMINOPHEN": "ACETAMINOPHEN", "TYLENOL": "ACETAMINOPHEN",
    "PARACETAMOL": "ACETAMINOPHEN",
    
    "METFORMIN": "METFORMIN", "GLUCOPHAGE": "METFORMIN",
    "ATORVASTATIN": "ATORVASTATIN", "LIPITOR": "ATORVASTATIN",
    "LISINOPRIL": "LISINOPRIL", "ZESTRIL": "LISINOPRIL",
    "SIMVASTATIN": "SIMVASTATIN", "ZOCOR": "SIMVASTATIN",
    "CLOPIDOGREL": "CLOPIDOGREL", "PLAVIX": "CLOPIDOGREL",
    "OMEPRAZOLE": "OMEPRAZOLE", "PRILOSEC": "OMEPRAZOLE",
    "SERTRALINE": "SERTRALINE", "ZOLOFT": "SERTRALINE",
    "AMOXICILLIN": "AMOXICILLIN", "AUGMENTIN": "AMOXICILLIN",
    "LEVOTHYROXINE": "LEVOTHYROXINE", "SYNTHROID": "LEVOTHYROXINE",
    "FUROSEMIDE": "FUROSEMIDE", "LASIX": "FUROSEMIDE",
    "DIGOXIN": "DIGOXIN", "LANOXIN": "DIGOXIN",
    "AMIODARONE": "AMIODARONE", "CORDARONE": "AMIODARONE",
}

GENERIC_TO_TRADE: Dict[str, List[str]] = {}
for _raw, _gen in DRUG_DICTIONARY.items():
    if _raw != _gen:
        GENERIC_TO_TRADE.setdefault(_gen, []).append(_raw)


def drug_dictionary_df() -> pd.DataFrame:
    return pd.DataFrame(
        {"drug_name_raw":  list(DRUG_DICTIONARY),
         "drug_name_norm": list(DRUG_DICTIONARY.values())}
    )


class DrugNameNormalizationError(Exception):
    def __init__(self, raw_name, reason: str, case_id=None):
        self.raw_name, self.reason, self.case_id = raw_name, reason, case_id
        super().__init__(f"[{case_id}] Cannot normalize {raw_name!r}: {reason}")


def canonical_key(raw) -> str:
    return re.sub(r"\s+", " ", str(raw).strip().upper())



def add_disproportionality_metrics(
    df: pd.DataFrame,
    *,
    min_reports: int = 3,
    prr_threshold: float = 2.0,
    chi2_threshold: float = 4.0,
    ror_ci_lower_threshold: float = 1.0,
) -> pd.DataFrame:
   
    out = df.copy()
    a = out["a"].to_numpy(float); b = out["b"].to_numpy(float)
    c = out["c"].to_numpy(float); d = out["d"].to_numpy(float)

    zero = (a == 0) | (b == 0) | (c == 0) | (d == 0)
    a2, b2, c2, d2 = a.copy(), b.copy(), c.copy(), d.copy()
    for arr in (a2, b2, c2, d2):
        arr[zero] += 0.5
    out["continuity_corrected"] = zero

    prr = (a2 / (a2 + b2)) / (c2 / (c2 + d2))
    ror = (a2 * d2) / (b2 * c2)
    out["PRR"], out["ROR"] = prr, ror

    se_r = np.sqrt(1 / a2 + 1 / b2 + 1 / c2 + 1 / d2)
    out["ROR_CI_low"]  = np.exp(np.log(ror) - 1.96 * se_r)
    out["ROR_CI_high"] = np.exp(np.log(ror) + 1.96 * se_r)

    se_p = np.sqrt(1 / a2 - 1 / (a2 + b2) + 1 / c2 - 1 / (c2 + d2))
    out["PRR_CI_low"]  = np.exp(np.log(prr) - 1.96 * se_p)
    out["PRR_CI_high"] = np.exp(np.log(prr) + 1.96 * se_p)

    n     = a2 + b2 + c2 + d2
    inner = np.maximum(np.abs(a2 * d2 - b2 * c2) - n / 2, 0.0)
    num   = n * inner ** 2
    den   = (a2 + b2) * (c2 + d2) * (a2 + c2) * (b2 + d2)
    out["PRR_chi2"] = np.where(den > 0, num / den, np.nan)

    out["signal_flag"] = (
        (out["a"] >= min_reports)
        & (out["PRR"] >= prr_threshold)
        & (out["PRR_chi2"] >= chi2_threshold)
        & (out["ROR_CI_low"] > ror_ci_lower_threshold)
    )
    return out


_BACKGROUND = ["HEADACHE", "NAUSEA", "RASH", "DIZZINESS",
               "ANAEMIA", "ATRIAL FIBRILLATION"]

_SERIOUS = {"GASTROINTESTINAL HAEMORRHAGE", "MYOCARDIAL INFARCTION",
            "ACUTE KIDNEY INJURY", "HEPATIC FAILURE", "ANAPHYLACTIC SHOCK",
            "STEVENS-JOHNSON SYNDROME", "RHABDOMYOLYSIS", "ANAEMIA"}

_ASSOCIATIONS: Dict[str, List] = {
    "WARFARIN":     [("GASTROINTESTINAL HAEMORRHAGE", 0.55), ("ANAEMIA", 0.15)],
    "ASPIRIN":      [("GASTROINTESTINAL HAEMORRHAGE", 0.35)],
    "CLOPIDOGREL":  [("GASTROINTESTINAL HAEMORRHAGE", 0.30)],
    "IBUPROFEN":    [("GASTROINTESTINAL HAEMORRHAGE", 0.22), ("ACUTE KIDNEY INJURY", 0.10)],
    "SIMVASTATIN":  [("RHABDOMYOLYSIS", 0.28)],
    "ATORVASTATIN": [("RHABDOMYOLYSIS", 0.14)],
    "METFORMIN":    [("HYPOGLYCAEMIA", 0.22)],
    "AMOXICILLIN":  [("ANAPHYLACTIC SHOCK", 0.12), ("RASH", 0.18)],
    "SERTRALINE":   [("HEADACHE", 0.15)],
    "DIGOXIN":      [("BRADYCARDIA", 0.20)],
    "AMIODARONE":   [("BRADYCARDIA", 0.15), ("ATRIAL FIBRILLATION", 0.10)],
    "LEVOTHYROXINE":[("ATRIAL FIBRILLATION", 0.08)],
    "OMEPRAZOLE":   [("ACUTE KIDNEY INJURY", 0.08)],
    "FUROSEMIDE":   [("ACUTE KIDNEY INJURY", 0.10)],
}

_DDI_BOOSTS = {
    ("WARFARIN",   "IBUPROFEN"):    ("GASTROINTESTINAL HAEMORRHAGE", 0.55),
    ("WARFARIN",   "ASPIRIN"):      ("GASTROINTESTINAL HAEMORRHAGE", 0.50),
    ("SIMVASTATIN","AMIODARONE"):   ("RHABDOMYOLYSIS", 0.45),
    ("CLOPIDOGREL","OMEPRAZOLE"):   ("GASTROINTESTINAL HAEMORRHAGE", 0.25),
    ("METFORMIN",  "FUROSEMIDE"):   ("HYPOGLYCAEMIA", 0.20),
}

_DRUG_POOL = sorted(set(DRUG_DICTIONARY.values()))
_W = np.array([
    3.0 if d in {"WARFARIN", "ASPIRIN", "IBUPROFEN", "METFORMIN", "SIMVASTATIN"}
    else 2.0 if d in {"ACETAMINOPHEN", "OMEPRAZOLE", "CLOPIDOGREL", "ATORVASTATIN"}
    else 1.0
    for d in _DRUG_POOL
])
_DRUG_WEIGHTS = _W / _W.sum()


def _messify(rng, generic: str) -> str:
    name = generic
    trades = GENERIC_TO_TRADE.get(generic, [])
    if trades and rng.random() < 0.35:
        name = trades[int(rng.integers(0, len(trades)))]
    r = rng.random()
    if r < 0.20:   name = name.lower()
    elif r < 0.40: name = name.title()
    if rng.random() < 0.10:
        name = f"  {name} "
    return name


def _make_case(rng, cid: str):
    n = int(rng.choice([1, 2, 3, 4], p=[0.35, 0.35, 0.20, 0.10]))
    drugs = list(rng.choice(_DRUG_POOL, size=n, replace=False, p=_DRUG_WEIGHTS))

    events = {str(rng.choice(_BACKGROUND)) for _ in range(int(rng.integers(0, 3)))}
    for d in drugs:
        for e, p in _ASSOCIATIONS.get(d, []):
            if rng.random() < p:
                events.add(e)
    ds = set(drugs)
    for (d1, d2), (e, p) in _DDI_BOOSTS.items():
        if d1 in ds and d2 in ds and rng.random() < p:
            events.add(e)
    if not events:
        events.add(str(rng.choice(_BACKGROUND)))

    serious = bool(_SERIOUS & events) or (rng.random() < 0.15)
    date = f"2023-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 29)):02d}"
    return cid, serious, date, [_messify(rng, d) for d in drugs], sorted(events)


def generate_synthetic_data(n_cases: int = 3000, seed: int = 42) -> None:
    """Write a structurally faithful FAERS-style CSV + XML corpus."""
    rng = np.random.default_rng(seed)
    cases = [_make_case(rng, str(i)) for i in range(1, n_cases + 1)]
    split = n_cases // 2

   
    rows = [{"primaryid": c, "drugname": r, "event": e,
             "serious": int(s), "receivedate": d}
            for c, s, d, raws, evs in cases[:split] for r in raws for e in evs]
    rows += [
        {"primaryid": "90001", "drugname": "", "event": "RASH",
         "serious": 0, "receivedate": "2023-05-01"},
        {"primaryid": "90002", "drugname": "   ", "event": "NAUSEA",
         "serious": 0, "receivedate": "2023-05-02"},
        {"primaryid": "90003", "drugname": "UNKNOWN-COMPOUND-XYZ", "event": "HEADACHE",
         "serious": 1, "receivedate": "2023-05-03"},
        {"primaryid": "90004", "drugname": "EXPERIMENTAL-9", "event": "DIZZINESS",
         "serious": 0, "receivedate": "2023-05-04"},
        {"primaryid": "90005", "drugname": "ASPIRIN EXTRA STRENGTH", "event": "NAUSEA",
         "serious": 0, "receivedate": "2023-05-05"},
    ]
    pd.DataFrame(rows).to_csv(RAW_CSV, index=False)

        
    root = ET.Element("faers")
    for c, s, d, raws, evs in cases[split:]:
        sr = ET.SubElement(root, "safetyreport")
        ET.SubElement(sr, "safetyreportid").text = c
        ET.SubElement(sr, "receivedate").text = d
        ET.SubElement(sr, "serious").text = "1" if s else "0"
        p = ET.SubElement(sr, "patient")
        for r in raws:
            ET.SubElement(ET.SubElement(p, "drug"), "medicinalproduct").text = r
        for e in evs:
            ET.SubElement(ET.SubElement(p, "reaction"), "reactionmeddrapt").text = e

    for bid, bad in [("91001", None),
                     ("91002", "UNKNOWN-COMPOUND-XYZ"),
                     ("91003", "")]:
        sr = ET.SubElement(root, "safetyreport")
        ET.SubElement(sr, "safetyreportid").text = bid
        ET.SubElement(sr, "receivedate").text = "2023-06-01"
        ET.SubElement(sr, "serious").text = "0"
        p = ET.SubElement(sr, "patient")
        drug = ET.SubElement(p, "drug")
        if bad is not None:
            ET.SubElement(drug, "medicinalproduct").text = bad
        ET.SubElement(ET.SubElement(p, "reaction"), "reactionmeddrapt").text = "RASH"

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(RAW_XML, encoding="utf-8", xml_declaration=True)


def ensure_data(force: bool = False) -> None:
    """Generate the synthetic corpus if it is missing (or if force=True)."""
    if force or not RAW_CSV.exists() or not RAW_XML.exists():
        print("[common] generating synthetic FAERS-style corpus ...")
        generate_synthetic_data()