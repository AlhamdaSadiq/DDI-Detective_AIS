from __future__ import annotations

import argparse
import json
from typing import Dict, List

import numpy as np
import pandas as pd
from xml.etree import ElementTree as ET

from .common import (
    DrugNameNormalizationError,
    DRUG_DICTIONARY,
    PROC_DIR,
    RAW_CSV,
    RAW_XML,
    SCHEMA,
    add_disproportionality_metrics,
    canonical_key,
    ensure_data,
)


class FAERSParser:
    def __init__(
        self,
        drug_dictionary: Dict[str, str] = DRUG_DICTIONARY,
        strict: bool = False,
    ) -> None:
        self.dict_ = {canonical_key(k): v for k, v in drug_dictionary.items()}
        self.strict = strict
        self.failures: List[Dict] = []


    def normalize_drug(self, raw, case_id=None) -> str:
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            raise DrugNameNormalizationError(raw, "missing drug name", case_id)
        if not str(raw).strip():
            raise DrugNameNormalizationError(raw, "blank drug name", case_id)

        key = canonical_key(raw)
        if key not in self.dict_:
            raise DrugNameNormalizationError(raw, "not in dictionary", case_id)
        return self.dict_[key]

    def _log(self, exc: DrugNameNormalizationError) -> None:
       
        self.failures.append(
            {"case_id": exc.case_id, "raw_name": exc.raw_name, "reason": exc.reason}
        )

    
    def parse_csv(self, path) -> pd.DataFrame:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = {"primaryid", "drugname", "event", "serious", "receivedate"} - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")

        rows: List[Dict] = []
        for r in df.itertuples(index=False):
            cid = str(r.primaryid).strip()
            try:
                drug = self.normalize_drug(r.drugname, cid)
            except DrugNameNormalizationError as exc:      # <-- handler 1
                self._log(exc)
                if self.strict:
                    raise
                continue

            event = str(r.event).strip().upper()
            if not event:
                continue
            rows.append(
                {
                    "case_id": cid,
                    "drug_name_norm": drug,
                    "event_term": event,
                    "serious": str(r.serious).strip().lower() in {"1", "true"},
                    "report_date": str(r.receivedate).strip(),
                    "source": "CSV",
                }
            )
        return pd.DataFrame(rows, columns=SCHEMA)

    
    def parse_xml(self, path) -> pd.DataFrame:
        root = ET.parse(path).getroot()
        reports = root.findall(".//safetyreport")
        if not reports and root.tag == "safetyreport":
            reports = [root]

        rows: List[Dict] = []
        for sr in reports:
            cid  = (sr.findtext("safetyreportid") or "").strip()
            ser  = (sr.findtext("serious") or "0").strip().lower() in {"1", "true"}
            date = (sr.findtext("receivedate") or "").strip()

            drugs: List[str] = []
            for d in sr.findall(".//drug"):
                try:
                    drugs.append(self.normalize_drug(d.findtext("medicinalproduct"), cid))
                except DrugNameNormalizationError as exc:  # <-- handler 2
                    self._log(exc)
                    if self.strict:
                        raise

            events = [
                (r.findtext("reactionmeddrapt") or "").strip().upper()
                for r in sr.findall(".//reaction")
            ]
            events = [e for e in events if e]

            for drug in drugs:
                for event in events:
                    rows.append(
                        {
                            "case_id": cid,
                            "drug_name_norm": drug,
                            "event_term": event,
                            "serious": ser,
                            "report_date": date,
                            "source": "XML",
                        }
                    )
        return pd.DataFrame(rows, columns=SCHEMA)

    
    def parse(self, csv_paths=(), xml_paths=()) -> pd.DataFrame:
        """Parse all supplied files, concatenate, de-duplicate."""
        frames = [self.parse_csv(p) for p in csv_paths]
        frames += [self.parse_xml(p) for p in xml_paths]
        if not frames:
            return pd.DataFrame(columns=SCHEMA)

        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates(
            subset=["case_id", "drug_name_norm", "event_term"]
        ).reset_index(drop=True)
        df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
        return df

    def failures_df(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.failures, columns=["case_id", "raw_name", "reason"]
        )



class DisproportionalityAnalyzer:
   
    def __init__(
        self,
        long_df: pd.DataFrame,
        min_reports: int = 3,
        prr_threshold: float = 2.0,
        chi2_threshold: float = 4.0,
        ror_ci_lower_threshold: float = 1.0,
    ) -> None:
        self.df = long_df.copy()
        self.kw = dict(
            min_reports=min_reports,
            prr_threshold=prr_threshold,
            chi2_threshold=chi2_threshold,
            ror_ci_lower_threshold=ror_ci_lower_threshold,
        )

   
    def _build_report_sets(self) -> None:
       
        self.reports_ = self.df.groupby("case_id", as_index=False).agg(
            serious=("serious", "max"),
            report_date=("report_date", "first"),
        )
        self.n_total = int(self.reports_["case_id"].nunique())

        self.report_drugs_  = self.df[["case_id", "drug_name_norm"]].drop_duplicates()
        self.report_events_ = self.df[["case_id", "event_term"]].drop_duplicates()
        self.n_drug_  = self.report_drugs_.groupby("drug_name_norm")["case_id"].nunique()
        self.n_event_ = self.report_events_.groupby("event_term")["case_id"].nunique()

      
        co = self.report_drugs_.merge(self.report_events_, on="case_id")

       
            co.groupby(["drug_name_norm", "event_term"])["case_id"]
              .nunique()
              .rename("a")
              .reset_index()
        )

    
    def compute_signals(self) -> pd.DataFrame:
        self._build_report_sets()

        drugs  = np.sort(self.n_drug_.index.to_numpy())
        events = np.sort(self.n_event_.index.to_numpy())

        pairs = pd.MultiIndex.from_product(
            [drugs, events], names=["drug_name_norm", "event_term"]
        ).to_frame(index=False)

        pairs["N_drug"]  = pairs["drug_name_norm"].map(self.n_drug_).astype(int)
        pairs["N_event"] = pairs["event_term"].map(self.n_event_).astype(int)
        pairs = pairs.merge(self.n_co_, on=["drug_name_norm", "event_term"], how="left")
        pairs["a"] = pairs["a"].fillna(0).astype(int)

        
        pairs["b"] = pairs["N_drug"]  - pairs["a"]
        pairs["c"] = pairs["N_event"] - pairs["a"]
        pairs["d"] = self.n_total - pairs["N_drug"] - pairs["N_event"] + pairs["a"]

        
        pairs["PRR_raw"] = (pairs["a"] / (pairs["a"] + pairs["b"])) / \
                           (pairs["c"] / (pairs["c"] + pairs["d"]))
        pairs["ROR_raw"] = (pairs["a"] / pairs["c"]) / \
                           (pairs["b"] / pairs["d"])

        
        pairs = add_disproportionality_metrics(pairs, **self.kw)

        return pairs.sort_values(
            ["signal_flag", "PRR"], ascending=[False, False]
        ).reset_index(drop=True)



def _self_test(parser: FAERSParser, analyzer: DisproportionalityAnalyzer,
               signals: pd.DataFrame) -> None:
   
    assert analyzer.n_total > 100, f"too few reports: {analyzer.n_total}"
    assert len(signals) > 50, f"too few drug-event pairs: {len(signals)}"

   
    assert len(parser.failures) >= 5, (
        f"expected >=5 normalization failures, got {len(parser.failures)}"
    )
    bad_names = {f["raw_name"] for f in parser.failures}
    assert any("UNKNOWN" in str(n).upper() for n in bad_names), \
        "expected at least one UNKNOWN-* drug in failures"

   
    assert signals["signal_flag"].sum() >= 1, "no signals flagged"

   
    valid = signals[signals["a"] >= 1]
    assert (valid["PRR"] > 0).all() and np.isfinite(valid["PRR"]).all()
    assert (valid["ROR"] > 0).all() and np.isfinite(valid["ROR"]).all()

    
    warfarin = signals[
        (signals["drug_name_norm"] == "WARFARIN") &
        (signals["event_term"] == "GASTROINTESTINAL HAEMORRHAGE")
    ]
    assert len(warfarin) == 1 and bool(warfarin["signal_flag"].iloc[0]), \
        "WARFARIN -> GI haemorrhage should be a flagged signal"

    print("[self-test] all Unit I invariants passed ✓")



def main() -> None:
    ap = argparse.ArgumentParser(description="Unit I — FAERS-style signal mining")
    ap.add_argument("--regen", action="store_true", help="regenerate sample corpus")
    args = ap.parse_args()

    ensure_data(force=args.regen)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

   
    parser  = FAERSParser()
    long_df = parser.parse(csv_paths=[RAW_CSV], xml_paths=[RAW_XML])
    if long_df.empty:
        raise SystemExit("No usable records parsed.")

    long_df.to_csv(PROC_DIR / "unit1_long_table.csv", index=False)
    parser.failures_df().to_csv(PROC_DIR / "unit1_parse_failures.csv", index=False)

    
    analyzer = DisproportionalityAnalyzer(long_df)
    signals  = analyzer.compute_signals()
    signals.to_csv(PROC_DIR / "unit1_signal_table.csv", index=False)

    
    _self_test(parser, analyzer, signals)

  
    flagged = signals[signals["signal_flag"]]
    cols = ["drug_name_norm", "event_term", "a",
            "PRR_raw", "ROR_raw", "PRR", "PRR_chi2",
            "ROR", "ROR_CI_low", "ROR_CI_high"]

    summary = {
        "n_reports":  analyzer.n_total,
        "n_drugs":    int(analyzer.n_drug_.shape[0]),
        "n_events":   int(analyzer.n_event_.shape[0]),
        "n_pairs":    int(len(signals)),
        "n_signals":  int(len(flagged)),
        "n_failures": int(len(parser.failures)),
        "top_10_signals": flagged.head(10)[cols].round(4).to_dict(orient="records"),
    }
    (PROC_DIR / "unit1_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Unit I — FAERS-style signal mining ===")
    print(f"Reports: {summary['n_reports']}   Drugs: {summary['n_drugs']}   "
          f"Events: {summary['n_events']}   Pairs: {summary['n_pairs']}   "
          f"Signals: {summary['n_signals']}   Failures: {summary['n_failures']}")
    print("\nTop 10 flagged signals:")
    print(flagged.head(10)[cols].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nArtifacts -> {PROC_DIR}")


if __name__ == "__main__":
    main()