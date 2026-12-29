# Credit Card Default Analysis Report

Generated automatically by `src/analyze.py` from `data.xls`.

## 1. Dataset Overview & Data Quality

- **Rows:** 30,000 clients (`ID` unique: `True`)
- **Overall default rate:** 22.12% (6,636 defaults vs 23,364 non-defaults)
- **Age range:** 21–79 (median 34.0, mean 35.49)
- **Credit limit (NT$):** 10,000–1,000,000 (median 140,000, mean 167,484)
- **Missing values in data columns:** 0
- **Dropped stray empty/error columns:** Unnamed: 25, Unnamed: 26, Unnamed: 27, Unnamed: 28
- **Undocumented `EDUCATION` codes (`0, 5, 6`) remapped to `Other (4)`:** 345 rows
- **Undocumented `MARRIAGE` code (`0`) remapped to `Other (3)`:** 54 rows
- **Exact duplicate rows (excluding `ID`):** 35 rows (56 feature-only duplicates excluding `ID` and target; Exact feature duplicates are preserved to match the standard 30,000-row benchmark.)

## 2. Top Correlations with Default

| Feature | Pearson r |
|---|---:|
| `months_delayed` | +0.3984 |
| `max_delay_months` | +0.3704 |
| `PAY_1` | +0.3248 |
| `PAY_2` | +0.2636 |
| `PAY_3` | +0.2353 |
| `PAY_4` | +0.2166 |
| `PAY_5` | +0.2041 |
| `PAY_6` | +0.1869 |
| `LIMIT_BAL` | -0.1535 |
| `avg_pay_amt` | -0.1024 |

## 3. Baseline Model Benchmark

Evaluated on a stratified 80/20 split (24,000 train / 6,000 test) with 5-fold stratified CV on the training set.
Best model by holdout ROC-AUC: **HistGradientBoosting**.

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | F1 (@0.5) | Precision | Recall | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7621 ± 0.0066 | 0.7494 | 0.5085 | 0.4158 | 0.6486 | 0.3060 | 0.1419 |
| Logistic Regression (Balanced) | 0.7630 ± 0.0062 | 0.7511 | 0.5037 | 0.5074 | 0.4365 | 0.6059 | 0.1927 |
| Random Forest | 0.7864 ± 0.0050 | 0.7768 | 0.5544 | 0.5381 | 0.4875 | 0.6006 | 0.1708 |
| HistGradientBoosting | 0.7851 ± 0.0042 | 0.7809 | 0.5568 | 0.4675 | 0.6634 | 0.3610 | 0.1347 |

## 4. Top Random Forest Feature Importances

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `PAY_1` | 0.1303 |
| 2 | `months_delayed` | 0.1273 |
| 3 | `max_delay_months` | 0.1168 |
| 4 | `PAY_2` | 0.0531 |
| 5 | `avg_pay_amt` | 0.0397 |
| 6 | `utilization_sep` | 0.0388 |
| 7 | `LIMIT_BAL` | 0.0357 |
| 8 | `PAY_3` | 0.0339 |
| 9 | `PAY_4` | 0.0318 |
| 10 | `pay_to_bill_ratio` | 0.0316 |

## 5. Generated Figures

### 01_target_and_demographics.png
![01_target_and_demographics.png](figures/01_target_and_demographics.png)

### 02_credit_limit_and_bill_trends.png
![02_credit_limit_and_bill_trends.png](figures/02_credit_limit_and_bill_trends.png)

### 03_repayment_status_default_rate.png
![03_repayment_status_default_rate.png](figures/03_repayment_status_default_rate.png)

### 04_correlation_heatmap.png
![04_correlation_heatmap.png](figures/04_correlation_heatmap.png)

### 05_model_evaluation.png
![05_model_evaluation.png](figures/05_model_evaluation.png)
