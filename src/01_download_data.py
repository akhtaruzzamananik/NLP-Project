"""Phase 1: Download, inspect, and filter the real-world NVD CVE & CWE dataset.

Source: https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025
Derived from the NIST National Vulnerability Database (NVD).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.config import (
    CLEAN_DATASET_PATH,
    DATA_DIR,
    HF_CACHE_DIR,
    HF_DATASET_ID,
    HF_DATASET_URL,
    LABEL2ID,
    LABELS,
    RESULTS_DIR,
    ensure_directories,
)

import pandas as pd
from datasets import load_dataset

REJECT_PATTERN = re.compile(
    r"(?:\*\*\s*REJECT\s*\*\*|\*\*\s*RESERVED\s*\*\*|Rejected reason:|DO NOT USE THIS CANDIDATE NUMBER)",
    flags=re.IGNORECASE,
)


def cvss3_to_severity(score: float) -> str:
    """Map numeric CVSS v3.x base score to official FIRST qualitative severity rating."""
    if score < 4.0:
        return "LOW"
    if score < 7.0:
        return "MEDIUM"
    if score < 9.0:
        return "HIGH"
    return "CRITICAL"


def extract_cve_year(cve_id: str) -> int | None:
    """Extract 4-digit publication year from CVE-YYYY-NNNNN."""
    if not isinstance(cve_id, str):
        return None
    match = re.match(r"^CVE-(\d{4})-", cve_id.strip())
    return int(match.group(1)) if match else None


def write_dataset_readme(summary: dict, out_path: Path) -> None:
    """Generate data/README_DATASET.md documenting provenance, filtering, and citations."""
    year_label = summary["selected_year_window"]
    class_rows = "\n".join(
        f"| `{lbl}` | {summary['filtered_class_counts'].get(lbl, 0):,} | "
        f"{summary['filtered_class_percentages'].get(lbl, 0.0):.2f}% |"
        for lbl in LABELS
    )
    readme = f"""# Dataset Documentation — NVD CVE Vulnerability Severity Corpus

## Source & Provenance
- **Dataset Repository:** [{HF_DATASET_ID}]({HF_DATASET_URL})
- **Original Data Authority:** NIST National Vulnerability Database (NVD) Official CVE/CVSS/CWE Feeds (1999–2025)
- **Raw Total Records:** {summary['raw_total_rows']:,}
- **Filtered Working Corpus:** **{summary['filtered_rows']:,} records** (`data/cve_cvss3_clean.parquet`)

## Principled Filtering Criteria
1. **CVSS v3.x Schema Consistency:** Retained only records with a valid numeric `CVSS-V3` score (`> 0.0`) so all samples share the standardized 4-tier CVSS v3.x qualitative severity scale (`LOW`: 0.1–3.9, `MEDIUM`: 4.0–6.9, `HIGH`: 7.0–8.9, `CRITICAL`: 9.0–10.0). Legacy CVSS v2 records were excluded because CVSS v2 lacked a `CRITICAL` tier.
2. **Noise & Placeholder Removal:** Removed rejected, reserved, and empty vulnerability entries (`** REJECT **`, `** RESERVED **`, `Rejected reason:`, or descriptions under 20 characters).
3. **Modern Temporal Window ({year_label}):** Selected all valid CVSS v3 vulnerabilities from `{year_label}` to reflect contemporary software security threats, modern CWE distributions, and reproducible local training without arbitrary subsampling.

## Class Distribution (Filtered Corpus)
| Severity Class | Sample Count | Percentage |
|---|---:|---:|
{class_rows}

- **Imbalance Ratio (Majority / Minority):** {summary['imbalance_ratio']:.2f}x
- **Unique CWE Categories Present:** {summary['unique_cwe_count']:,}
- **Exact Duplicate Descriptions Found (preserved for Phase 3 preprocessing report):** {summary['exact_duplicate_descriptions']:,}

## Columns in `cve_cvss3_clean.parquet`
- `cve_id`: Unique NVD identifier (e.g., `CVE-2024-XXXXX`)
- `year`: Publication year extracted from `cve_id`
- `description`: Raw English vulnerability disclosure text
- `cvss_v3`: Numeric CVSS v3.x base score (0.1–10.0)
- `severity`: Qualitative 4-class target label (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`)
- `label`: Integer target encoding (`LOW=0, MEDIUM=1, HIGH=2, CRITICAL=3`)
- `cwe_id`: Common Weakness Enumeration identifier (e.g., `CWE-79`, `CWE-89`, `UNKNOWN`)

## Reproducibility
```bash
python -m src.01_download_data --min-year {summary['min_year']} --max-year {summary['max_year']}
```

## Citation
- National Institute of Standards and Technology (NIST), *National Vulnerability Database (NVD)*, https://nvd.nist.gov/
- FIRST.org, *Common Vulnerability Scoring System v3.1: Specification Document*, https://www.first.org/cvss/v3.1/specification-document
- S. Vinokur, *CVE and CWE Dataset (1999–2025)*, Hugging Face Datasets, {HF_DATASET_URL}
"""
    out_path.write_text(readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and filter NVD CVE dataset.")
    parser.add_argument("--inspect-only", action="store_true", help="Only print raw & per-year stats without saving.")
    parser.add_argument("--min-year", type=int, default=2025, help="Minimum CVE year (inclusive).")
    parser.add_argument("--max-year", type=int, default=2025, help="Maximum CVE year (inclusive).")
    args = parser.parse_args()

    ensure_directories()
    print(f"[Phase 1] Loading Hugging Face dataset: {HF_DATASET_ID}")
    print(f"[Phase 1] Cache directory: {HF_CACHE_DIR}")

    ds = load_dataset(HF_DATASET_ID, split="train", cache_dir=str(HF_CACHE_DIR / "datasets"))
    raw_df = ds.to_pandas()
    raw_total_rows = len(raw_df)
    print(f"[Phase 1] Loaded raw dataset: {raw_total_rows:,} rows x {len(raw_df.columns)} columns")
    print(f"[Phase 1] Columns: {list(raw_df.columns)}")

    raw_missing = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}
    print("[Phase 1] Raw missing values:", raw_missing)

    # Parse core fields cleanly
    df = pd.DataFrame({
        "cve_id": raw_df["CVE-ID"].astype(str).str.strip(),
        "description": raw_df["DESCRIPTION"],
        "cvss_v3": pd.to_numeric(raw_df["CVSS-V3"], errors="coerce"),
        "cvss_v2": pd.to_numeric(raw_df["CVSS-V2"], errors="coerce"),
        "cvss_v4": pd.to_numeric(raw_df["CVSS-V4"], errors="coerce"),
        "raw_severity": raw_df["SEVERITY"].astype(str).str.strip().str.upper(),
        "cwe_id": raw_df["CWE-ID"].fillna("UNKNOWN").astype(str).str.strip(),
    })
    df["year"] = df["cve_id"].apply(extract_cve_year)

    # Step 1: Valid non-null description & non-rejected
    has_desc = df["description"].notna() & (df["description"].astype(str).str.strip().str.len() >= 20)
    is_rejected = df["description"].fillna("").astype(str).str.contains(REJECT_PATTERN)
    has_cvss3 = df["cvss_v3"].notna() & (df["cvss_v3"] > 0.0) & (df["cvss_v3"] <= 10.0)

    valid_cvss3 = df[has_desc & (~is_rejected) & has_cvss3].copy()
    valid_cvss3["severity"] = valid_cvss3["cvss_v3"].apply(cvss3_to_severity)
    valid_cvss3["label"] = valid_cvss3["severity"].map(LABEL2ID)

    # Verify consistency between raw_severity and derived CVSS v3 severity
    raw_match_rate = float((valid_cvss3["raw_severity"] == valid_cvss3["severity"]).mean() * 100.0)
    print(f"[Phase 1] Total valid CVSS v3 non-rejected CVEs (all years): {len(valid_cvss3):,}")
    print(f"[Phase 1] Raw SEVERITY vs CVSS-V3 derived match rate: {raw_match_rate:.2f}%")

    # Per-year breakdown (2018-2025)
    print("\n[Phase 1] Valid CVSS v3 CVE counts by year (2018-2025):")
    year_counts = valid_cvss3["year"].value_counts().sort_index()
    for yr, cnt in year_counts.items():
        if yr is not None and yr >= 2018:
            sub = valid_cvss3[valid_cvss3["year"] == yr]["severity"].value_counts().to_dict()
            print(f"  {int(yr)}: {cnt:6,d}  | { {k: sub.get(k, 0) for k in LABELS} }")

    if args.inspect_only:
        return

    # Step 2: Temporal window filter
    filtered = valid_cvss3[
        (valid_cvss3["year"] >= args.min_year) & (valid_cvss3["year"] <= args.max_year)
    ].copy()
    filtered["description"] = filtered["description"].astype(str).str.strip()
    filtered["year"] = filtered["year"].astype(int)
    filtered = filtered[["cve_id", "year", "description", "cvss_v3", "severity", "label", "cwe_id"]].reset_index(drop=True)

    class_counts = {lbl: int((filtered["severity"] == lbl).sum()) for lbl in LABELS}
    total_filtered = len(filtered)
    class_pcts = {lbl: round(class_counts[lbl] / total_filtered * 100.0, 2) for lbl in LABELS}
    imbalance_ratio = round(max(class_counts.values()) / max(1, min(class_counts.values())), 2)
    dup_desc_count = int(filtered["description"].duplicated().sum())
    dup_cve_count = int(filtered["cve_id"].duplicated().sum())

    filtered.to_parquet(CLEAN_DATASET_PATH, index=False)
    print(f"\n[Phase 1] Saved filtered corpus ({total_filtered:,} rows) -> {CLEAN_DATASET_PATH}")
    print(f"[Phase 1] Class counts: {class_counts}")
    print(f"[Phase 1] Class %:      {class_pcts} (Imbalance ratio: {imbalance_ratio}x)")
    print(f"[Phase 1] Exact duplicate descriptions: {dup_desc_count:,} | duplicate CVE IDs: {dup_cve_count:,}")

    year_window_str = f"{args.min_year}–{args.max_year}" if args.min_year != args.max_year else f"{args.min_year}"
    summary = {
        "source_dataset_id": HF_DATASET_ID,
        "source_url": HF_DATASET_URL,
        "raw_total_rows": raw_total_rows,
        "raw_columns": list(raw_df.columns),
        "raw_missing_counts": raw_missing,
        "raw_cvss_v3_non_null": int(df["cvss_v3"].notna().sum()),
        "raw_cvss_v2_non_null": int(df["cvss_v2"].notna().sum()),
        "raw_cvss_v4_non_null": int(df["cvss_v4"].notna().sum()),
        "rejected_or_reserved_rows": int(is_rejected.sum()),
        "all_years_valid_cvss3_rows": int(len(valid_cvss3)),
        "cvss3_severity_match_rate_pct": round(raw_match_rate, 2),
        "min_year": args.min_year,
        "max_year": args.max_year,
        "selected_year_window": year_window_str,
        "filtered_rows": total_filtered,
        "filtered_class_counts": class_counts,
        "filtered_class_percentages": class_pcts,
        "imbalance_ratio": imbalance_ratio,
        "exact_duplicate_descriptions": dup_desc_count,
        "duplicate_cve_ids": dup_cve_count,
        "unique_cwe_count": int(filtered["cwe_id"].nunique()),
        "year_breakdown_filtered": {
            str(int(k)): int(v) for k, v in filtered["year"].value_counts().sort_index().items()
        },
        "file_size_mb": round(CLEAN_DATASET_PATH.stat().st_size / (1024 * 1024), 2),
    }

    summary_path = RESULTS_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_dataset_readme(summary, DATA_DIR / "README_DATASET.md")
    print(f"[Phase 1] Wrote summary -> {summary_path}")
    print(f"[Phase 1] Wrote dataset doc -> {DATA_DIR / 'README_DATASET.md'}")


if __name__ == "__main__":
    main()
