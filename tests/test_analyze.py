"""Unit tests for data cleaning and summary helpers in src.analyze."""

import pandas as pd

from src.analyze import TARGET_COL, clean_data, compute_eda_summary


def _make_sample_raw_df() -> pd.DataFrame:
    rows = []
    for i in range(1, 11):
        rows.append(
            {
                "ID": i,
                "LIMIT_BAL": 50_000 * i,
                "SEX": 1 if i % 2 == 0 else 2,
                "EDUCATION": [0, 1, 2, 3, 4, 5, 6, 1, 2, 3][i - 1],
                "MARRIAGE": [0, 1, 2, 3, 1, 2, 1, 2, 1, 2][i - 1],
                "AGE": 22 + i * 3,
                "PAY_0": -1 if i % 3 else 2,
                "PAY_2": 0,
                "PAY_3": 0,
                "PAY_4": -1,
                "PAY_5": 0,
                "PAY_6": 0,
                "BILL_AMT1": 10_000 * i,
                "BILL_AMT2": 9_000 * i,
                "BILL_AMT3": 8_000 * i,
                "BILL_AMT4": 7_000 * i,
                "BILL_AMT5": 6_000 * i,
                "BILL_AMT6": 5_000 * i,
                "PAY_AMT1": 2_000 * i,
                "PAY_AMT2": 2_000 * i,
                "PAY_AMT3": 2_000 * i,
                "PAY_AMT4": 2_000 * i,
                "PAY_AMT5": 2_000 * i,
                "PAY_AMT6": 2_000 * i,
                "default payment next month": 1 if i % 3 == 0 else 0,
                "Unnamed: 25": None,
            }
        )
    return pd.DataFrame(rows)


def test_clean_data_harmonizes_columns_and_codes() -> None:
    raw = _make_sample_raw_df()
    cleaned, summary = clean_data(raw)

    assert "Unnamed: 25" not in cleaned.columns
    assert "PAY_1" in cleaned.columns and "PAY_0" not in cleaned.columns
    assert TARGET_COL in cleaned.columns
    assert set(cleaned["EDUCATION"].unique()).issubset({1, 2, 3, 4})
    assert set(cleaned["MARRIAGE"].unique()).issubset({1, 2, 3})
    assert summary["dropped_unnamed_columns"] == ["Unnamed: 25"]
    assert summary["undocumented_education_codes_remapped_to_other"] == 3
    assert summary["undocumented_marriage_codes_remapped_to_other"] == 1
    assert "utilization_sep" in cleaned.columns
    assert "months_delayed" in cleaned.columns


def test_compute_eda_summary_counts_match() -> None:
    raw = _make_sample_raw_df()
    cleaned, summary = clean_data(raw)
    eda = compute_eda_summary(cleaned, summary)

    assert eda["overview"]["total_clients"] == 10
    assert eda["overview"]["total_defaults"] == 3
    assert eda["overview"]["total_non_defaults"] == 7
    assert sum(r["count"] for r in eda["default_rate_by_sex"]) == 10
    assert len(eda["monthly_bill_and_payment_trends"]) == 6
