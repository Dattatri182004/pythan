#!/usr/bin/env python3
"""Reproducible EDA, visualization, and baseline modeling for data.xls.

Dataset: Default of Credit Card Clients (Taiwan, April-September 2005),
originally published by Yeh & Lien (2009) via the UCI Machine Learning Repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sns.set_theme(style="whitegrid", context="notebook", palette="muted")

PAY_COLS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
MONTH_LABELS = ["Sep 2005", "Aug 2005", "Jul 2005", "Jun 2005", "May 2005", "Apr 2005"]
TARGET_COL = "default_next_month"

SEX_MAP = {1: "Male", 2: "Female"}
EDUCATION_MAP = {1: "Graduate School", 2: "University", 3: "High School", 4: "Other"}
MARRIAGE_MAP = {1: "Married", 2: "Single", 3: "Other"}
PAY_STATUS_MAP = {
    -2: "No consumption (-2)",
    -1: "Paid in full (-1)",
    0: "Revolving credit (0)",
    1: "1 mo delay (1)",
    2: "2 mo delay (2)",
    3: "3 mo delay (3)",
    4: "4 mo delay (4)",
    5: "5 mo delay (5)",
    6: "6 mo delay (6)",
    7: "7 mo delay (7)",
    8: "8+ mo delay (8)",
}

PALETTE_TARGET = {0: "#2a7b9b", 1: "#d95f43"}


def load_raw_data(input_path: Path, sheet_name: str = "Data", header: int = 1) -> pd.DataFrame:
    """Load the Excel dataset using calamine (preferred) with xlrd fallback."""
    try:
        return pd.read_excel(input_path, sheet_name=sheet_name, header=header, engine="calamine")
    except Exception:
        return pd.read_excel(input_path, sheet_name=sheet_name, header=header, engine="xlrd")


def clean_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean columns, harmonize undocumented codes, and derive analysis features."""
    df = raw_df.copy()

    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    rename_map = {
        "PAY_0": "PAY_1",
        "default payment next month": TARGET_COL,
    }
    df = df.rename(columns=rename_map)

    all_cols_excl_id = [c for c in df.columns if c != "ID"]
    feature_cols_raw = [c for c in df.columns if c not in {"ID", TARGET_COL}]
    duplicate_excl_id = int(df.duplicated(subset=all_cols_excl_id).sum())
    duplicate_features_only = int(df.duplicated(subset=feature_cols_raw).sum())
    missing_values_total = int(df.isna().sum().sum())

    # Record undocumented category counts before harmonizing into "Other".
    undoc_education_count = int(df["EDUCATION"].isin([0, 5, 6]).sum())
    undoc_marriage_count = int(df["MARRIAGE"].isin([0]).sum())

    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4}).astype(int)
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3}).astype(int)
    df["SEX"] = df["SEX"].astype(int)
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    # Human-readable labels for EDA and reporting.
    df["sex_label"] = df["SEX"].map(SEX_MAP)
    df["education_label"] = df["EDUCATION"].map(EDUCATION_MAP)
    df["marriage_label"] = df["MARRIAGE"].map(MARRIAGE_MAP)

    df["age_group"] = pd.cut(
        df["AGE"],
        bins=[20, 29, 39, 49, 59, 100],
        labels=["21-29", "30-39", "40-49", "50-59", "60+"],
        include_lowest=True,
    ).astype(str)

    df["limit_tier"] = pd.cut(
        df["LIMIT_BAL"],
        bins=[0, 50_000, 100_000, 200_000, 350_000, 2_000_000],
        labels=["<=50k", "50k-100k", "100k-200k", "200k-350k", ">350k"],
        include_lowest=True,
    ).astype(str)

    # Engineered behavioral features (row-wise only, no target leakage).
    df["total_bill_amt"] = df[BILL_COLS].sum(axis=1)
    df["total_pay_amt"] = df[PAY_AMT_COLS].sum(axis=1)
    df["avg_bill_amt"] = df[BILL_COLS].mean(axis=1)
    df["avg_pay_amt"] = df[PAY_AMT_COLS].mean(axis=1)
    df["utilization_sep"] = (df["BILL_AMT1"] / df["LIMIT_BAL"].replace(0, np.nan)).fillna(0.0).clip(-1.0, 5.0)
    df["pay_to_bill_ratio"] = np.where(
        df["total_bill_amt"] > 0,
        (df["total_pay_amt"] / df["total_bill_amt"]).clip(0.0, 5.0),
        0.0,
    )
    df["months_delayed"] = (df[PAY_COLS] >= 1).sum(axis=1)
    df["max_delay_months"] = df[PAY_COLS].clip(lower=0).max(axis=1)

    quality_summary = {
        "rows_raw": int(len(raw_df)),
        "cols_raw": int(raw_df.shape[1]),
        "rows_clean": int(len(df)),
        "dropped_unnamed_columns": [str(c) for c in unnamed_cols],
        "missing_values_in_data_columns": missing_values_total,
        "duplicate_rows_excl_id": duplicate_excl_id,
        "duplicate_feature_rows_excl_id_and_target": duplicate_features_only,
        "id_is_unique": bool(df["ID"].is_unique) if "ID" in df.columns else None,
        "undocumented_education_codes_remapped_to_other": undoc_education_count,
        "undocumented_marriage_codes_remapped_to_other": undoc_marriage_count,
        "note_on_duplicates": "Exact feature duplicates are preserved to match the standard 30,000-row benchmark.",
    }
    return df, quality_summary


def _group_default_table(df: pd.DataFrame, col: str, order: list[str] | None = None) -> list[dict[str, Any]]:
    grouped = (
        df.groupby(col, observed=False)[TARGET_COL]
        .agg(count="count", defaults="sum", default_rate="mean")
        .reset_index()
    )
    if order is not None:
        cat = pd.Categorical(grouped[col], categories=order, ordered=True)
        grouped = grouped.assign(_ord=cat).sort_values("_ord").drop(columns="_ord")
    rows = []
    for _, row in grouped.iterrows():
        rows.append(
            {
                "category": str(row[col]),
                "count": int(row["count"]),
                "defaults": int(row["defaults"]),
                "default_rate": round(float(row["default_rate"]), 4),
            }
        )
    return rows


def compute_eda_summary(df: pd.DataFrame, quality_summary: dict[str, Any]) -> dict[str, Any]:
    """Compute core descriptive statistics and grouped default rates."""
    numeric_for_corr = [
        TARGET_COL,
        "LIMIT_BAL",
        "AGE",
        *PAY_COLS,
        "BILL_AMT1",
        "PAY_AMT1",
        "avg_bill_amt",
        "avg_pay_amt",
        "utilization_sep",
        "pay_to_bill_ratio",
        "months_delayed",
        "max_delay_months",
    ]
    corr_with_target = (
        df[numeric_for_corr]
        .corr()[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    monthly_trends = []
    for i, (bill_col, pay_col, label) in enumerate(zip(BILL_COLS, PAY_AMT_COLS, MONTH_LABELS)):
        monthly_trends.append(
            {
                "month_index": i + 1,
                "label": label,
                "mean_bill_amt": round(float(df[bill_col].mean()), 2),
                "median_bill_amt": round(float(df[bill_col].median()), 2),
                "mean_pay_amt": round(float(df[pay_col].mean()), 2),
                "median_pay_amt": round(float(df[pay_col].median()), 2),
            }
        )

    pay_1_stats = _group_default_table(
        df.assign(PAY_1_str=df["PAY_1"].astype(int).astype(str)),
        "PAY_1_str",
        order=[str(k) for k in sorted(df["PAY_1"].unique())],
    )

    return {
        "data_quality": quality_summary,
        "overview": {
            "total_clients": int(len(df)),
            "total_defaults": int(df[TARGET_COL].sum()),
            "total_non_defaults": int((df[TARGET_COL] == 0).sum()),
            "overall_default_rate": round(float(df[TARGET_COL].mean()), 4),
            "age_min": int(df["AGE"].min()),
            "age_max": int(df["AGE"].max()),
            "age_median": round(float(df["AGE"].median()), 1),
            "age_mean": round(float(df["AGE"].mean()), 2),
            "limit_bal_min": round(float(df["LIMIT_BAL"].min()), 2),
            "limit_bal_median": round(float(df["LIMIT_BAL"].median()), 2),
            "limit_bal_mean": round(float(df["LIMIT_BAL"].mean()), 2),
            "limit_bal_max": round(float(df["LIMIT_BAL"].max()), 2),
        },
        "default_rate_by_sex": _group_default_table(df, "sex_label", ["Male", "Female"]),
        "default_rate_by_education": _group_default_table(
            df, "education_label", ["Graduate School", "University", "High School", "Other"]
        ),
        "default_rate_by_marriage": _group_default_table(
            df, "marriage_label", ["Married", "Single", "Other"]
        ),
        "default_rate_by_age_group": _group_default_table(
            df, "age_group", ["21-29", "30-39", "40-49", "50-59", "60+"]
        ),
        "default_rate_by_limit_tier": _group_default_table(
            df, "limit_tier", ["<=50k", "50k-100k", "100k-200k", "200k-350k", ">350k"]
        ),
        "default_rate_by_pay_1": pay_1_stats,
        "monthly_bill_and_payment_trends": monthly_trends,
        "top_correlations_with_target": [
            {"feature": k, "pearson_r": round(float(v), 4)} for k, v in corr_with_target.items()
        ],
    }


def train_and_evaluate(df: pd.DataFrame, seed: int = 42) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train baseline classifiers with stratified split and cross-validation."""
    num_cols = [
        "LIMIT_BAL",
        "AGE",
        *PAY_COLS,
        *BILL_COLS,
        *PAY_AMT_COLS,
        "avg_bill_amt",
        "avg_pay_amt",
        "utilization_sep",
        "pay_to_bill_ratio",
        "months_delayed",
        "max_delay_months",
    ]
    cat_cols = ["SEX", "EDUCATION", "MARRIAGE"]

    X = df[num_cols + cat_cols].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "Logistic Regression (Balanced)": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=12,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            steps=[
                ("prep", preprocessor),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=6,
                        learning_rate=0.05,
                        max_iter=250,
                        min_samples_leaf=30,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    metrics_summary: dict[str, Any] = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate_test": round(float(y_test.mean()), 4),
        "models": {},
    }
    artifacts: dict[str, Any] = {"y_test": y_test.to_numpy(), "curves": {}, "rf_importances": []}

    best_name = ""
    best_roc = -1.0

    for name, pipe in models.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        roc_auc = float(roc_auc_score(y_test, y_proba))
        pr_auc = float(average_precision_score(y_test, y_proba))
        f1 = float(f1_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        brier = float(brier_score_loss(y_test, y_proba))
        cm = confusion_matrix(y_test, y_pred).tolist()

        metrics_summary["models"][name] = {
            "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores.std()), 4),
            "test_roc_auc": round(roc_auc, 4),
            "test_pr_auc": round(pr_auc, 4),
            "test_f1": round(f1, 4),
            "test_precision": round(prec, 4),
            "test_recall": round(rec, 4),
            "test_brier_score": round(brier, 4),
            "confusion_matrix": {
                "tn": cm[0][0],
                "fp": cm[0][1],
                "fn": cm[1][0],
                "tp": cm[1][1],
            },
        }

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        p_curve, r_curve, _ = precision_recall_curve(y_test, y_proba)
        artifacts["curves"][name] = {
            "fpr": fpr,
            "tpr": tpr,
            "precision": p_curve,
            "recall": r_curve,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        }

        if name == "Random Forest":
            feat_names = pipe.named_steps["prep"].get_feature_names_out()
            importances = pipe.named_steps["clf"].feature_importances_
            top_idx = np.argsort(importances)[::-1][:15]
            artifacts["rf_importances"] = [
                (feat_names[i].replace("num__", "").replace("cat__", ""), float(importances[i]))
                for i in top_idx
            ]

        if roc_auc > best_roc:
            best_roc = roc_auc
            best_name = name

    metrics_summary["best_model_by_roc_auc"] = best_name
    metrics_summary["top_random_forest_features"] = [
        {"feature": f, "importance": round(v, 4)} for f, v in artifacts["rf_importances"]
    ]
    return metrics_summary, artifacts


def _annotate_bars(ax: plt.Axes, fmt: str = "{:.1f}%", fontsize: int = 9) -> None:
    for patch in ax.patches:
        h = patch.get_height()
        if h > 0:
            ax.annotate(
                fmt.format(h),
                (patch.get_x() + patch.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=fontsize,
                xytext=(0, 3),
                textcoords="offset points",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            )


def generate_figures(
    df: pd.DataFrame, eda: dict[str, Any], model_artifacts: dict[str, Any], fig_dir: Path
) -> list[str]:
    """Generate publication-ready EDA and model-evaluation figures."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Target & Demographics
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Credit Card Default Rate by Demographic Segment (n = 30,000)", fontsize=14, fontweight="bold")

    sections = [
        (axes[0, 0], eda["default_rate_by_sex"], "Default Rate by Sex"),
        (axes[0, 1], eda["default_rate_by_education"], "Default Rate by Education"),
        (axes[1, 0], eda["default_rate_by_marriage"], "Default Rate by Marital Status"),
        (axes[1, 1], eda["default_rate_by_age_group"], "Default Rate by Age Group"),
    ]
    overall_pct = eda["overview"]["overall_default_rate"] * 100
    for ax, rows, title in sections:
        labels = [r["category"] for r in rows]
        rates = [r["default_rate"] * 100 for r in rows]
        counts = [r["count"] for r in rows]
        colors = ["#2a7b9b", "#4597a8", "#7fb3b8", "#c98562", "#d95f43"][: len(labels)]
        ax.bar(range(len(labels)), rates, color=colors, edgecolor="white")
        ax.axhline(overall_pct, color="#333333", linestyle="--", linewidth=1, label=f"Overall ({overall_pct:.1f}%)")
        _annotate_bars(ax)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Default Rate (%)")
        ax.set_ylim(0, max(rates) * 1.28)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([f"{l}\n(n={c:,})" for l, c in zip(labels, counts)], fontsize=8.5)
        ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = fig_dir / "01_target_and_demographics.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Credit Limit Tier & Monthly Bill vs Payment Trends
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Credit Limits, Statement Balances, and Repayments (Apr-Sep 2005)", fontsize=14, fontweight="bold")

    tiers = eda["default_rate_by_limit_tier"]
    axes[0].bar(
        [r["category"] for r in tiers],
        [r["default_rate"] * 100 for r in tiers],
        color="#d95f43",
        alpha=0.88,
        edgecolor="white",
    )
    axes[0].axhline(overall_pct, color="#333333", linestyle="--", linewidth=1, label=f"Overall ({overall_pct:.1f}%)")
    _annotate_bars(axes[0])
    axes[0].set_title("Default Rate by Credit Limit Tier (NT$)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Default Rate (%)")
    axes[0].set_xlabel("Credit Limit Tier")
    axes[0].set_ylim(0, max(r["default_rate"] * 100 for r in tiers) * 1.25)
    axes[0].legend(loc="upper right", fontsize=9)

    trends = list(reversed(eda["monthly_bill_and_payment_trends"]))
    months = [t["label"].replace(" 2005", "") for t in trends]
    mean_bills = [t["mean_bill_amt"] / 1000 for t in trends]
    mean_pays = [t["mean_pay_amt"] / 1000 for t in trends]
    x = np.arange(len(months))
    width = 0.38
    axes[1].bar(x - width / 2, mean_bills, width, label="Mean Bill Statement", color="#2a7b9b")
    axes[1].bar(x + width / 2, mean_pays, width, label="Mean Payment Made", color="#52a37a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(months)
    axes[1].set_ylabel("Amount (Thousands NT$)")
    axes[1].set_title("Average Monthly Bill vs Payment Amount", fontsize=11, fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = fig_dir / "02_credit_limit_and_bill_trends.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    generated.append(p2.name)

    # 3. Repayment Status Default Rate & Delay Count
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Repayment History Is the Strongest Default Signal", fontsize=14, fontweight="bold")

    pay1_rows = eda["default_rate_by_pay_1"]
    pay_labels = [r["category"] for r in pay1_rows]
    pay_rates = [r["default_rate"] * 100 for r in pay1_rows]
    bar_colors = ["#2a7b9b" if int(l) <= 0 else "#d95f43" for l in pay_labels]
    axes[0].bar(pay_labels, pay_rates, color=bar_colors, edgecolor="white")
    axes[0].axhline(overall_pct, color="#333333", linestyle="--", linewidth=1, label=f"Overall ({overall_pct:.1f}%)")
    _annotate_bars(axes[0], fmt="{:.0f}%", fontsize=8.5)
    axes[0].set_title("Default Rate by September Repayment Status (PAY_1)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Status (-2=No Use, -1=Paid Full, 0=Revolving, >=1=Months Delayed)")
    axes[0].set_ylabel("Default Rate (%)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(loc="upper left", fontsize=9)

    delay_grp = (
        df.groupby("months_delayed")[TARGET_COL]
        .agg(count="count", default_rate="mean")
        .reset_index()
    )
    axes[1].bar(
        delay_grp["months_delayed"].astype(str),
        delay_grp["default_rate"] * 100,
        color="#c95b45",
        edgecolor="white",
    )
    axes[1].axhline(overall_pct, color="#333333", linestyle="--", linewidth=1, label=f"Overall ({overall_pct:.1f}%)")
    _annotate_bars(axes[1], fmt="{:.1f}%", fontsize=8.5)
    axes[1].set_title("Default Rate by Number of Delayed Months (Apr-Sep)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Count of Months with PAY_t >= 1")
    axes[1].set_ylabel("Default Rate (%)")
    axes[1].set_ylim(0, 95)
    axes[1].legend(loc="upper left", fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "03_repayment_status_default_rate.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Correlation Heatmap
    corr_cols = [
        TARGET_COL,
        "LIMIT_BAL",
        "AGE",
        "PAY_1",
        "PAY_2",
        "PAY_3",
        "months_delayed",
        "max_delay_months",
        "utilization_sep",
        "pay_to_bill_ratio",
        "avg_bill_amt",
        "avg_pay_amt",
    ]
    corr_mat = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    mask = np.triu(np.ones_like(corr_mat, dtype=bool))
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix (Selected Numeric & Engineered Features)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    p4 = fig_dir / "04_correlation_heatmap.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    generated.append(p4.name)

    # 5. Model Evaluation (ROC, PR, Top Feature Importances)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.suptitle("Baseline Model Evaluation (Stratified 80/20 Holdout Split)", fontsize=14, fontweight="bold")

    curves = model_artifacts["curves"]
    for name, c in curves.items():
        axes[0].plot(c["fpr"], c["tpr"], linewidth=2, label=f"{name} (AUC={c['roc_auc']:.3f})")
        axes[1].plot(c["recall"], c["precision"], linewidth=2, label=f"{name} (AP={c['pr_auc']:.3f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axes[0].set_title("ROC Curves", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8)

    baseline_ap = float(np.mean(model_artifacts["y_test"]))
    axes[1].axhline(baseline_ap, linestyle="--", color="gray", linewidth=1, label=f"Baseline ({baseline_ap:.3f})")
    axes[1].set_title("Precision-Recall Curves", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8)

    top_feats = list(reversed(model_artifacts["rf_importances"][:12]))
    axes[2].barh([f for f, _ in top_feats], [v for _, v in top_feats], color="#2a7b9b")
    axes[2].set_title("Top 12 Random Forest Features", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Mean Decrease in Impurity")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p5 = fig_dir / "05_model_evaluation.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    generated.append(p5.name)

    return generated


def write_markdown_report(eda: dict[str, Any], model_metrics: dict[str, Any], figures: list[str], report_path: Path) -> None:
    """Render a concise Markdown analysis report from computed metrics."""
    ov = eda["overview"]
    dq = eda["data_quality"]
    best = model_metrics["best_model_by_roc_auc"]

    lines = [
        "# Credit Card Default Analysis Report",
        "",
        "Generated automatically by `src/analyze.py` from `data.xls`.",
        "",
        "## 1. Dataset Overview & Data Quality",
        "",
        f"- **Rows:** {ov['total_clients']:,} clients (`ID` unique: `{dq['id_is_unique']}`)",
        f"- **Overall default rate:** {ov['overall_default_rate'] * 100:.2f}% ({ov['total_defaults']:,} defaults vs {ov['total_non_defaults']:,} non-defaults)",
        f"- **Age range:** {ov['age_min']}–{ov['age_max']} (median {ov['age_median']}, mean {ov['age_mean']})",
        f"- **Credit limit (NT$):** {ov['limit_bal_min']:,.0f}–{ov['limit_bal_max']:,.0f} (median {ov['limit_bal_median']:,.0f}, mean {ov['limit_bal_mean']:,.0f})",
        f"- **Missing values in data columns:** {dq['missing_values_in_data_columns']}",
        f"- **Dropped stray empty/error columns:** {', '.join(dq['dropped_unnamed_columns']) or 'None'}",
        f"- **Undocumented `EDUCATION` codes (`0, 5, 6`) remapped to `Other (4)`:** {dq['undocumented_education_codes_remapped_to_other']} rows",
        f"- **Undocumented `MARRIAGE` code (`0`) remapped to `Other (3)`:** {dq['undocumented_marriage_codes_remapped_to_other']} rows",
        f"- **Exact duplicate rows (excluding `ID`):** {dq['duplicate_rows_excl_id']} rows ({dq['duplicate_feature_rows_excl_id_and_target']} feature-only duplicates excluding `ID` and target; {dq['note_on_duplicates']})",
        "",
        "## 2. Top Correlations with Default",
        "",
        "| Feature | Pearson r |",
        "|---|---:|",
    ]
    for item in eda["top_correlations_with_target"][:10]:
        lines.append(f"| `{item['feature']}` | {item['pearson_r']:+.4f} |")

    lines.extend(
        [
            "",
            "## 3. Baseline Model Benchmark",
            "",
            f"Evaluated on a stratified 80/20 split ({model_metrics['train_rows']:,} train / {model_metrics['test_rows']:,} test) with 5-fold stratified CV on the training set.",
            f"Best model by holdout ROC-AUC: **{best}**.",
            "",
            "| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | F1 (@0.5) | Precision | Recall | Brier |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, m in model_metrics["models"].items():
        lines.append(
            f"| {name} | {m['cv_roc_auc_mean']:.4f} ± {m['cv_roc_auc_std']:.4f} | "
            f"{m['test_roc_auc']:.4f} | {m['test_pr_auc']:.4f} | {m['test_f1']:.4f} | "
            f"{m['test_precision']:.4f} | {m['test_recall']:.4f} | {m['test_brier_score']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Top Random Forest Feature Importances",
            "",
            "| Rank | Feature | Importance |",
            "|---:|---|---:|",
        ]
    )
    for i, item in enumerate(model_metrics["top_random_forest_features"][:10], start=1):
        lines.append(f"| {i} | `{item['feature']}` | {item['importance']:.4f} |")

    lines.extend(["", "## 5. Generated Figures", ""])
    for fig_name in figures:
        lines.append(f"### {fig_name}")
        lines.append(f"![{fig_name}](figures/{fig_name})")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze credit card default data.xls and train baseline models.")
    parser.add_argument("--input", type=Path, default=Path("data.xls"), help="Path to input .xls file")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"), help="Directory for reports and figures")
    parser.add_argument("--export-csv", type=Path, default=None, help="Optional path to export cleaned CSV")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_df = load_raw_data(args.input)
    clean_df, quality_summary = clean_data(raw_df)

    if args.export_csv is not None:
        args.export_csv.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(args.export_csv, index=False)

    eda_summary = compute_eda_summary(clean_df, quality_summary)
    model_metrics, model_artifacts = train_and_evaluate(clean_df, seed=args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.output_dir / "figures"
    figures = generate_figures(clean_df, eda_summary, model_artifacts, fig_dir)

    metrics_payload = {"eda": eda_summary, "modeling": model_metrics, "figures": figures}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    write_markdown_report(eda_summary, model_metrics, figures, args.output_dir / "REPORT.md")

    print(f"Loaded {quality_summary['rows_clean']:,} rows; overall default rate = {eda_summary['overview']['overall_default_rate']:.4%}")
    print(f"Best model by test ROC-AUC: {model_metrics['best_model_by_roc_auc']}")
    for name, m in model_metrics["models"].items():
        print(f"  - {name}: CV AUC={m['cv_roc_auc_mean']:.4f}, Test AUC={m['test_roc_auc']:.4f}, PR-AUC={m['test_pr_auc']:.4f}, F1={m['test_f1']:.4f}")
    print(f"Wrote {args.output_dir / 'metrics.json'}, {args.output_dir / 'REPORT.md'}, and {len(figures)} figures to {fig_dir}")


if __name__ == "__main__":
    main()
