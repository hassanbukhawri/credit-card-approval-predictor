"""
data_loader.py
==============
Handles downloading, cleaning, encoding, and scaling the
UCI Credit Card Approval dataset.
"""

import io
import requests
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# ── Column names (UCI dataset has no header) ──────────────────────────────────
COLUMN_NAMES = [
    "Gender", "Age", "Debt", "Married", "BankCustomer",
    "EducationLevel", "Ethnicity", "YearsEmployed", "PriorDefault",
    "Employed", "CreditScore", "DriversLicense", "Citizen",
    "ZipCode", "Income", "ApprovalStatus"
]

CATEGORICAL_COLS = [
    "Gender", "Married", "BankCustomer", "EducationLevel",
    "Ethnicity", "PriorDefault", "Employed", "DriversLicense",
    "Citizen"
]

NUMERIC_COLS = ["Age", "Debt", "YearsEmployed", "CreditScore", "Income"]
DROP_COLS    = ["ZipCode"]
TARGET       = "ApprovalStatus"

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "credit-screening/crx.data"
)


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────
def load_data() -> dict:
    """
    Full pipeline: download → clean → encode → scale → SMOTE.
    """
    pipeline_log = []

    # ── Step 1: Download ──────────────────────────────────────────────────
    pipeline_log.append(("Download", "Fetching UCI Credit Approval dataset …"))
    df_raw = _download()
    pipeline_log.append(("Download", f"  {len(df_raw):,} rows, {df_raw.shape[1]} columns loaded"))

    # ── Step 2: Missing values ────────────────────────────────────────────
    pipeline_log.append(("Missing Values", "Replacing '?' with NaN and imputing …"))
    df = _handle_missing(df_raw.copy())
    pipeline_log.append(("Missing Values", "  Imputed — 0 missing values remain"))

    # ── Step 3: Drop low-signal columns ──────────────────────────────────
    df = df.drop(columns=DROP_COLS)

    # ── Step 4: Encode categoricals ───────────────────────────────────────
    pipeline_log.append(("Encoding", "Label-encoding categorical features …"))
    df, encoders = _encode(df)
    pipeline_log.append(("Encoding", f"  {len(CATEGORICAL_COLS)} columns encoded"))

    df_clean = df.copy()

    # ── Step 5: Split ─────────────────────────────────────────────────────
    feature_names = [c for c in df.columns if c != TARGET]
    X = df[feature_names].values.astype(float)
    y = df[TARGET].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Step 6: Scale ─────────────────────────────────────────────────────
    pipeline_log.append(("Scaling", "Applying StandardScaler …"))
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    pipeline_log.append(("Scaling", "  All features scaled to mean=0, std=1"))

    # ── Step 7: SMOTE ─────────────────────────────────────────────────────
    pipeline_log.append(("SMOTE", "Balancing classes with SMOTE …"))
    before = dict(zip(*np.unique(y_train, return_counts=True)))
    sm = SMOTE(random_state=42)
    X_train, y_train = sm.fit_resample(X_train, y_train)
    after = dict(zip(*np.unique(y_train, return_counts=True)))
    pipeline_log.append(("SMOTE", f"  Before: {before} → After: {after}"))

    return {
        "df_raw":        df_raw,
        "df_clean":      df_clean,
        "X_train":       X_train,
        "X_test":        X_test,
        "y_train":       y_train,
        "y_test":        y_test,
        "feature_names": feature_names,
        "encoders":      encoders,
        "scaler":        scaler,
        "pipeline_log":  pipeline_log,
    }


def encode_input(raw_inputs: dict, encoders: dict, scaler, feature_names: list) -> np.ndarray:
    """Encode and scale a single applicant input dict for inference."""
    row = {}
    for col in feature_names:
        val = raw_inputs[col]
        if col in encoders:
            val = int(encoders[col].transform([val])[0])
        else:
            val = float(val)
        row[col] = val

    df_row = pd.DataFrame([row])[feature_names]
    return scaler.transform(df_row.values.astype(float))


# ─────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────
def _download() -> pd.DataFrame:
    resp = requests.get(DATASET_URL, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(
        io.StringIO(resp.text),
        header=None,
        names=COLUMN_NAMES,
        na_values="?"
    )
    return df


def _handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    # Numeric: cast then fill with median (pandas 3.x CoW-safe)
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    # Categorical: fill with mode (CoW-safe)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).replace("nan", np.nan)
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


def _encode(df: pd.DataFrame) -> tuple:
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # Encode target: '+' → 1 (approved), '-' → 0 (rejected)
    df[TARGET] = (df[TARGET].astype(str).str.strip() == "+").astype(int)
    return df, encoders