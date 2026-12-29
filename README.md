# Credit Card Default Analysis (`pythan`)

Open-source, reproducible Python exploratory data analysis (EDA), visualization, and baseline machine learning benchmark for the **Default of Credit Card Clients** dataset (`data.xls`, 30,000 clients).

[![CI](https://github.com/Dattatri182004/pythan/actions/workflows/ci.yml/badge.svg)](https://github.com/Dattatri182004/pythan/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Key Findings

From `data.xls` (generated automatically by [`src/analyze.py`](src/analyze.py); see full output in [`reports/REPORT.md`](reports/REPORT.md) and [`reports/metrics.json`](reports/metrics.json)):

- **Overall default rate:** **22.12%** (6,636 defaults vs. 23,364 non-defaults across 30,000 clients).
- **Repayment history dominates risk:**
  - Clients with revolving credit (`PAY_1 = 0`, n = 14,737) default at **12.8%**, compared to **34.0%** at 1 month delayed (`PAY_1 = 1`, n = 3,688) and **69.1%** at 2 months delayed (`PAY_1 = 2`, n = 2,667).
  - Engineered delay features `months_delayed` (`r = +0.3984`) and `max_delay_months` (`r = +0.3704`) show the strongest linear correlations with next-month default.
- **Credit limit gradient:** Default risk declines steadily from **31.8%** (`LIMIT_BAL <= NT$50k`, n = 7,676) to **13.4%** (`LIMIT_BAL > NT$350k`, n = 3,357).
- **Baseline model performance (stratified 80/20 split, 5-fold CV):**

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | F1 (@0.5) | Precision | Recall | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7621 ± 0.0066 | 0.7494 | 0.5085 | 0.4158 | 0.6486 | 0.3060 | 0.1419 |
| Logistic Regression (Balanced) | 0.7630 ± 0.0062 | 0.7511 | 0.5037 | 0.5074 | 0.4365 | 0.6059 | 0.1927 |
| Random Forest | 0.7864 ± 0.0050 | 0.7768 | 0.5544 | 0.5381 | 0.4875 | 0.6006 | 0.1708 |
| **HistGradientBoosting** | 0.7851 ± 0.0042 | **0.7809** | **0.5568** | 0.4675 | 0.6634 | 0.3610 | **0.1347** |

## Visual Highlights

| Repayment History & Delay Count | Model Evaluation (ROC / PR / Feature Importance) |
|---|---|
| ![Repayment status default rate](reports/figures/03_repayment_status_default_rate.png) | ![Model evaluation](reports/figures/05_model_evaluation.png) |

Additional figures in [`reports/figures/`](reports/figures/):
- [`01_target_and_demographics.png`](reports/figures/01_target_and_demographics.png) — Default rates by sex, education, marital status, and age group.
- [`02_credit_limit_and_bill_trends.png`](reports/figures/02_credit_limit_and_bill_trends.png) — Default rate by credit limit tier and average monthly bill vs. payment trends.
- [`04_correlation_heatmap.png`](reports/figures/04_correlation_heatmap.png) — Pearson correlation matrix across numeric and engineered features.

## Quickstart

```bash
git clone https://github.com/Dattatri182004/pythan.git
cd pythan

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests
python -m pytest -v

# Reproduce the full EDA report, metrics JSON, and figures
python -m src.analyze --input data.xls --output-dir reports

# Optionally export a cleaned CSV locally (gitignored)
python -m src.analyze --input data.xls --output-dir reports --export-csv outputs/cleaned_credit_default.csv
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--input` | `data.xls` | Path to the input Excel workbook (`.xls`) |
| `--output-dir` | `reports` | Destination directory for `REPORT.md`, `metrics.json`, and `figures/` |
| `--export-csv` | `None` | Optional path to save the cleaned dataset with engineered features |
| `--seed` | `42` | Random seed for train/test splitting, CV, and model training |

## Repository Structure

```text
pythan/
├── .github/workflows/ci.yml   # Automated syntax check and unit tests
├── reports/
│   ├── figures/               # Generated PNG visualizations
│   ├── REPORT.md              # Auto-generated Markdown analysis report
│   └── metrics.json           # Machine-readable EDA & model metrics
├── src/
│   ├── __init__.py
│   └── analyze.py             # End-to-end cleaning, EDA, plotting & ML pipeline
├── tests/
│   └── test_analyze.py        # Unit tests for data-cleaning and EDA helpers
├── data.xls                   # Original untouched dataset (30,000 rows)
├── requirements.txt           # Python dependencies
├── .gitignore
├── LICENSE                    # MIT License
└── README.md
```

## Data Dictionary & Quality Notes

Original file `data.xls` (sheet `Data`, column headers on row 2 / `header=1`) contains the **Default of Credit Card Clients (Taiwan, Apr–Sep 2005)** dataset:

- `ID`: Client identifier (`1..30000`, unique).
- `LIMIT_BAL`: Credit limit in NT dollars (`10,000–1,000,000`, median `140,000`).
- `SEX`: `1` = Male, `2` = Female.
- `EDUCATION`: `1` = Graduate School, `2` = University, `3` = High School, `4` = Other.
  - Undocumented raw codes `0`, `5`, `6` (345 rows) are harmonized to `4` (Other).
- `MARRIAGE`: `1` = Married, `2` = Single, `3` = Other.
  - Undocumented raw code `0` (54 rows) is harmonized to `3` (Other).
- `AGE`: Age in years (`21–79`, median `34`).
- `PAY_0` (renamed to `PAY_1` for consistency with `BILL_AMT1`/`PAY_AMT1`), `PAY_2..PAY_6`: Monthly repayment status from Sep 2005 back to Apr 2005 (`-2` = no consumption, `-1` = paid in full, `0` = revolving credit, `1..8` = months delayed).
- `BILL_AMT1..BILL_AMT6`: Monthly bill statement amounts (NT$).
- `PAY_AMT1..PAY_AMT6`: Previous monthly payment amounts (NT$).
- `default payment next month` (renamed to `default_next_month`): Binary target (`1` = default, `0` = non-default).

### Data Cleaning Summary
- **0 missing values** across all 25 core columns.
- **4 stray trailing columns dropped** (`Unnamed: 25` through `Unnamed: 28`, containing only Excel error cells `#VALUE!`/`#NAME?`).
- **35 exact duplicate rows (excluding `ID`)** and **56 feature-only duplicates (excluding `ID` and target)** are documented and preserved to match the standard 30,000-row benchmark.

### Attribution & Responsible Use
- Original dataset source: Yeh, I. C., & Lien, C. H. (2009), *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*, Expert Systems with Applications, 36(2), 2473–2480 (UCI Machine Learning Repository).
- This repository is for **educational, analytical, and benchmarking purposes only**. Do not deploy baseline models trained on historical 2005 data for real-world credit decisions without fairness, calibration, regulatory, and domain review.

## License

Code and documentation in this repository are released under the [MIT License](LICENSE).