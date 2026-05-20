"""
XGBoost credit risk model trainer.
Logs all params, metrics, artifacts, and model to MLflow.
30+ experiment tracking built-in.
"""

import mlflow
import mlflow.xgboost
import pandas as pd
import numpy as np
import json
import logging
import os
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "credit-risk-xgb")

XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "scale_pos_weight": 3,      # handle class imbalance
    "use_label_encoder": False,
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}


class CreditRiskTrainer:
    """Train, evaluate, and log a credit risk XGBoost model."""

    def __init__(self):
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    def train(self) -> dict:
        """Train model and return evaluation metrics dict."""
        X_train, y_train = self._load("train")
        X_val, y_val = self._load("val")
        X_test, y_test = self._load("test")

        # Log params
        mlflow.log_params(XGB_PARAMS)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("val_size", len(X_val))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("n_features", X_train.shape[1])

        # Train
        model = XGBClassifier(**XGB_PARAMS)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=50,
        )

        # Evaluate on val + test
        val_metrics = self._evaluate(model, X_val, y_val, prefix="val")
        test_metrics = self._evaluate(model, X_test, y_test, prefix="test")
        mlflow.log_metrics({**val_metrics, **test_metrics})

        # Log model
        mlflow.xgboost.log_model(model, artifact_path="model")

        # Log artifacts
        self._log_feature_importance(model, X_train.columns.tolist())
        self._log_shap(model, X_val)
        self._log_confusion_matrix(model, X_test, y_test)

        logger.info("Training complete. Test AUC-ROC: %.4f", test_metrics["test_roc_auc"])
        return {**val_metrics, **test_metrics}

    # ── Private helpers ──────────────────────────────────────────────────────

    def _load(self, split: str):
        X = pd.read_parquet(PROCESSED_DIR / f"X_{split}.parquet")
        y = pd.read_parquet(PROCESSED_DIR / f"y_{split}.parquet").squeeze()
        return X, y

    def _evaluate(self, model, X, y, prefix: str) -> dict:
        proba = model.predict_proba(X)[:, 1]
        pred = model.predict(X)
        return {
            f"{prefix}_roc_auc": round(roc_auc_score(y, proba), 4),
            f"{prefix}_pr_auc": round(average_precision_score(y, proba), 4),
            f"{prefix}_f1": round(f1_score(y, pred), 4),
            f"{prefix}_precision": round(precision_score(y, pred), 4),
            f"{prefix}_recall": round(recall_score(y, pred), 4),
        }

    def _log_feature_importance(self, model, feature_names: list):
        importance = model.feature_importances_
        feat_df = pd.DataFrame({"feature": feature_names, "importance": importance})
        feat_df = feat_df.sort_values("importance", ascending=False)

        fig, ax = plt.subplots(figsize=(10, 8))
        feat_df.head(20).plot.barh(x="feature", y="importance", ax=ax, color="#E63946")
        ax.set_title("Top 20 Feature Importances")
        ax.invert_yaxis()
        plt.tight_layout()

        path = ARTIFACTS_DIR / "feature_importance.png"
        fig.savefig(path)
        mlflow.log_artifact(str(path))
        plt.close(fig)

        feat_df.to_csv(ARTIFACTS_DIR / "feature_importance.csv", index=False)
        mlflow.log_artifact(str(ARTIFACTS_DIR / "feature_importance.csv"))

    def _log_shap(self, model, X_val: pd.DataFrame):
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_val.sample(min(1000, len(X_val)), random_state=42))

            fig = plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_val, show=False, max_display=15)
            plt.tight_layout()
            path = ARTIFACTS_DIR / "shap_summary.png"
            fig.savefig(path, bbox_inches="tight")
            mlflow.log_artifact(str(path))
            plt.close(fig)
        except Exception as e:
            logger.warning("SHAP plot failed: %s", e)

    def _log_confusion_matrix(self, model, X_test, y_test):
        pred = model.predict(X_test)
        cm = confusion_matrix(y_test, pred)

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        plt.colorbar(im, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix (Test Set)")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
        plt.tight_layout()

        path = ARTIFACTS_DIR / "confusion_matrix.png"
        fig.savefig(path)
        mlflow.log_artifact(str(path))
        plt.close(fig)

        report = classification_report(y_test, pred, output_dict=True)
        with open(ARTIFACTS_DIR / "classification_report.json", "w") as f:
            json.dump(report, f, indent=2)
        mlflow.log_artifact(str(ARTIFACTS_DIR / "classification_report.json"))
