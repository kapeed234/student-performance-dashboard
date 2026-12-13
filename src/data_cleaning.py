"""Data loading, cleaning, and preprocessing utilities for Student Performance datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DATASET_SOURCES = {
    "UCI Math (student-mat.csv)": DATA_DIR / "student-mat.csv",
    "UCI Portuguese (student-por.csv)": DATA_DIR / "student-por.csv",
    "UCI Combined (Math + Portuguese)": None,
}


@dataclass
class CleaningReport:
    """Summary of all data cleaning operations applied to the raw dataset."""

    raw_rows: int
    raw_cols: int
    cleaned_rows: int
    cleaned_cols: int
    duplicates_removed: int
    missing_values_before: int
    missing_values_after: int
    outliers_capped: int
    dropped_high_missing_cols: list[str] = field(default_factory=list)
    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    steps_applied: list[str] = field(default_factory=list)


def load_dataset(source_name: str, uploaded_file: Any = None) -> pd.DataFrame:
    """Load a built-in UCI dataset or a user-uploaded CSV file."""
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        sample = raw_bytes[:2048].decode("utf-8", errors="ignore")
        sep = ";" if sample.count(";") > sample.count(",") else ","
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, sep=sep)

    if source_name == "UCI Combined (Math + Portuguese)":
        df_mat = pd.read_csv(DATA_DIR / "student-mat.csv", sep=";").assign(subject="Math")
        df_por = pd.read_csv(DATA_DIR / "student-por.csv", sep=";").assign(subject="Portuguese")
        return pd.concat([df_mat, df_por], ignore_index=True)

    path = DATASET_SOURCES.get(source_name)
    if path is None or not path.exists():
        raise FileNotFoundError(f"Dataset not found for source: {source_name}")
    return pd.read_csv(path, sep=";")


def clean_dataset(
    df_raw: pd.DataFrame,
    remove_duplicates: bool = True,
    handle_missing: bool = True,
    cap_outliers: bool = True,
    target_mode: str = "Binary (Pass / Fail)",
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean the raw student dataset and derive the performance target column."""
    df = df_raw.copy()
    raw_rows, raw_cols = df.shape
    steps: list[str] = []

    # 1. Standardize column names and strip string whitespace
    df.columns = [str(c).strip() for c in df.columns]
    obj_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in obj_cols:
        df[col] = df[col].astype("string").str.strip()
    steps.append("Trimmed whitespace from column names and text values.")

    # 2. Remove exact duplicates
    duplicates_removed = 0
    if remove_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before - len(df)
        steps.append(f"Removed {duplicates_removed} duplicate row(s).")

    # 3. Handle missing values
    missing_before = int(df.isna().sum().sum())
    dropped_cols: list[str] = []
    if handle_missing and missing_before > 0:
        high_missing = [c for c in df.columns if df[c].isna().mean() > 0.5]
        if high_missing:
            df = df.drop(columns=high_missing)
            dropped_cols = high_missing
            steps.append(f"Dropped columns with >50% missing values: {', '.join(high_missing)}.")

        for col in df.columns:
            if df[col].isna().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median())
                else:
                    mode_vals = df[col].mode(dropna=True)
                    fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                    df[col] = df[col].fillna(fill_val)
        steps.append("Imputed missing numeric values with median and categorical values with mode.")
    elif handle_missing:
        steps.append("Checked for missing values (0 missing values found).")

    missing_after = int(df.isna().sum().sum())

    # 4. Cap extreme outliers using IQR on non-grade numeric columns (e.g., absences)
    outliers_capped = 0
    if cap_outliers:
        protected = {"G1", "G2", "G3"}
        for col in df.select_dtypes(include=[np.number]).columns:
            if col in protected:
                continue
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                mask = (df[col] < lower) | (df[col] > upper)
                count = int(mask.sum())
                if count > 0:
                    df[col] = df[col].clip(lower=lower, upper=upper)
                    outliers_capped += count
        steps.append(f"Capped {outliers_capped} outlier value(s) using the 1.5x IQR rule.")

    # 5. Derive target column from G3 (or fallback numeric target)
    grade_col = "G3" if "G3" in df.columns else df.select_dtypes(include=[np.number]).columns[-1]
    if target_mode.startswith("Binary"):
        threshold = 10 if grade_col == "G3" else float(df[grade_col].median())
        df["performance_label"] = np.where(df[grade_col] >= threshold, "Pass", "Fail")
        steps.append(f"Created binary target `performance_label` (Pass if {grade_col} >= {threshold:g}, else Fail).")
    else:
        if grade_col == "G3":
            df["performance_label"] = pd.cut(
                df[grade_col],
                bins=[-1, 9, 13, 20],
                labels=["Low (<10)", "Medium (10-13)", "High (14-20)"],
            ).astype(str)
        else:
            df["performance_label"] = pd.qcut(
                df[grade_col], q=3, labels=["Low", "Medium", "High"], duplicates="drop"
            ).astype(str)
        steps.append(f"Created multi-class target `performance_label` from `{grade_col}`.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols and c != "performance_label"]

    report = CleaningReport(
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        cleaned_rows=df.shape[0],
        cleaned_cols=df.shape[1],
        duplicates_removed=duplicates_removed,
        missing_values_before=missing_before,
        missing_values_after=missing_after,
        outliers_capped=outliers_capped,
        dropped_high_missing_cols=dropped_cols,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        steps_applied=steps,
    )
    return df, report
