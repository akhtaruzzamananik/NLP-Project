# Dataset Documentation — NVD CVE Vulnerability Severity Corpus

## Source & Provenance
- **Dataset Repository:** [stasvinokur/cve-and-cwe-dataset-1999-2025](https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025)
- **Original Data Authority:** NIST National Vulnerability Database (NVD) Official CVE/CVSS/CWE Feeds (1999–2025)
- **Raw Total Records:** 280,694
- **Filtered Working Corpus:** **12,137 records** (`data/cve_cvss3_clean.parquet`)

## Principled Filtering Criteria
1. **CVSS v3.x Schema Consistency:** Retained only records with a valid numeric `CVSS-V3` score (`> 0.0`) so all samples share the standardized 4-tier CVSS v3.x qualitative severity scale (`LOW`: 0.1–3.9, `MEDIUM`: 4.0–6.9, `HIGH`: 7.0–8.9, `CRITICAL`: 9.0–10.0). Legacy CVSS v2 records were excluded because CVSS v2 lacked a `CRITICAL` tier.
2. **Noise & Placeholder Removal:** Removed rejected, reserved, and empty vulnerability entries (`** REJECT **`, `** RESERVED **`, `Rejected reason:`, or descriptions under 20 characters).
3. **Modern Temporal Window (2025):** Selected all valid CVSS v3 vulnerabilities from `2025` to reflect contemporary software security threats, modern CWE distributions, and reproducible local training without arbitrary subsampling.

## Class Distribution (Filtered Corpus)
| Severity Class | Sample Count | Percentage |
|---|---:|---:|
| `LOW` | 446 | 3.67% |
| `MEDIUM` | 5,464 | 45.02% |
| `HIGH` | 4,540 | 37.41% |
| `CRITICAL` | 1,687 | 13.90% |

- **Imbalance Ratio (Majority / Minority):** 12.25x
- **Unique CWE Categories Present:** 379
- **Exact Duplicate Descriptions Found (preserved for Phase 3 preprocessing report):** 415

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
python -m src.01_download_data --min-year 2025 --max-year 2025
```

## Citation
- National Institute of Standards and Technology (NIST), *National Vulnerability Database (NVD)*, https://nvd.nist.gov/
- FIRST.org, *Common Vulnerability Scoring System v3.1: Specification Document*, https://www.first.org/cvss/v3.1/specification-document
- S. Vinokur, *CVE and CWE Dataset (1999–2025)*, Hugging Face Datasets, https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025
