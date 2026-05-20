"""
Feature engineering and train/val/test split for credit risk model.
Handles categorical encoding, missing values, and feature scaling.
"""

import pandas as pd
import numpy as np
import pickle
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)

RAW_PATH = Path("data/raw/credit_data.csv")
PROCESSED_DIR = Path("data/processed")

CATEGORICAL_FEATURES = ["term", "grade", "emp_length", "home_ownership", "purpose"]
NUMERIC_FEATURES = [
    "loan_amnt", "funded_amnt", "int_rate", "annual_inc",
    "dti", "delinq_2yrs", "fico_range_low", "fico_range_high",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
]
TARGET = "loan_status"
POSITIVE_LABELS = {"Charged Off", "Default", "Late (31-120 days)"}


class Preprocessor:
    """End-to-end preprocessing pipeline."""

    def run(self):
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df = self._load()
        df = self._clean(df)
        df = self._encode_target(df)
        df = self._engineer_features(df)
        df = self._encode_categoricals(df)
        df = self._impute_and_scale(df)
        self._split_and_save(df)
        logger.info("Preprocessing complete. Shape: %s", df.shape)

    # ── Private helpers ──────────────────────────────────────────────────────

    def _load(self) -> pd.DataFrame:
        logger.info("Loading raw data from %s", RAW_PATH)
        return pd.read_csv(RAW_PATH, low_memory=False)

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        # Strip % from int_rate / revol_util
        for col in ["int_rate", "revol_util"]:
            if df[col].dtype == object:
                df[col] = df[col].str.replace("%", "").astype(float)

        # Standardise emp_length to numeric years
        emp_map = {
            "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3,
            "4 years": 4, "5 years": 5, "6 years": 6, "7 years": 7,
            "8 years": 8, "9 years": 9, "10+ years": 10,
        }
        df["emp_length"] = df["emp_length"].map(emp_map)

        # Standardise term to int months
        if df["term"].dtype == object:
            df["term"] = df["term"].str.extract(r"(\d+)").astype(float)

        # Drop irrelevant / leakage columns if present
        drop_cols = [c for c in ["id", "member_id", "url", "desc", "title"] if c in df.columns]
        df.drop(columns=drop_cols, inplace=True)

        return df

    def _encode_target(self, df: pd.DataFrame) -> pd.DataFrame:
        df["target"] = df[TARGET].apply(lambda x: 1 if x in POSITIVE_LABELS else 0)
        df.drop(columns=[TARGET], inplace=True)
        logger.info("Target distribution:\n%s", df["target"].value_counts())
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["loan_to_income"] = df["loan_amnt"] / (df["annual_inc"] + 1)
        df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
        df["revol_to_income"] = df["revol_bal"] / (df["annual_inc"] + 1)
        return df

    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        encoders = {}
        for col in CATEGORICAL_FEATURES:
            if col not in df.columns:
                continue
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

        with open(PROCESSED_DIR / "label_encoders.pkl", "wb") as f:
            pickle.dump(encoders, f)

        return df

    def _impute_and_scale(self, df: pd.DataFrame) -> pd.DataFrame:
        feature_cols = [c for c in df.columns if c != "target"]

        imputer = SimpleImputer(strategy="median")
        df[feature_cols] = imputer.fit_transform(df[feature_cols])

        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])

        with open(PROCESSED_DIR / "imputer.pkl", "wb") as f:
            pickle.dump(imputer, f)
        with open(PROCESSED_DIR / "scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)

        return df

    def _split_and_save(self, df: pd.DataFrame):
        X = df.drop(columns=["target"])
        y = df["target"]

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )

        for name, (X_split, y_split) in {
            "train": (X_train, y_train),
            "val": (X_val, y_val),
            "test": (X_test, y_test),
        }.items():
            X_split.to_parquet(PROCESSED_DIR / f"X_{name}.parquet", index=False)
            y_split.to_frame().to_parquet(PROCESSED_DIR / f"y_{name}.parquet", index=False)

        logger.info(
            "Split sizes — Train: %d | Val: %d | Test: %d",
            len(X_train), len(X_val), len(X_test),
        )
