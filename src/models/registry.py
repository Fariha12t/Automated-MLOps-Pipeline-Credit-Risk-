"""
Model registry — compare challenger vs champion and promote if better.
Uses MLflow Model Registry with stage transitions (Staging → Production).
"""

import mlflow
import mlflow.xgboost
import logging
import os
from mlflow.tracking import MlflowClient
from typing import Tuple, Optional

logger = logging.getLogger(__name__)

REGISTERED_MODEL_NAME = os.getenv("MLFLOW_REGISTERED_MODEL", "credit-risk-xgb")
PROMOTION_METRIC = "test_roc_auc"      # metric used to compare models
PROMOTION_THRESHOLD = 0.001            # new model must beat champion by this margin


class ModelRegistry:
    """Promote challenger to Production if it beats the current champion."""

    def __init__(self):
        self.client = MlflowClient()

    def promote_if_better(self, run_id: str) -> Tuple[bool, Optional[str]]:
        """
        Register the model from run_id.
        Promote to Production if it beats the current Production model.
        Returns (registered: bool, version: str | None).
        """
        # Register new model version
        model_uri = f"runs:/{run_id}/model"
        version_info = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
        new_version = version_info.version
        logger.info("Registered new model version: %s", new_version)

        # Get new model's metric
        new_run = self.client.get_run(run_id)
        new_metric = new_run.data.metrics.get(PROMOTION_METRIC, 0.0)

        # Get current Production model metric
        champ_metric = self._get_production_metric()

        logger.info(
            "Challenger %s=%.4f | Champion %s=%.4f | Threshold=%.4f",
            PROMOTION_METRIC, new_metric,
            PROMOTION_METRIC, champ_metric,
            PROMOTION_THRESHOLD,
        )

        if new_metric >= champ_metric + PROMOTION_THRESHOLD:
            # Archive current production model
            self._archive_production()

            # Promote challenger to Production
            self.client.transition_model_version_stage(
                name=REGISTERED_MODEL_NAME,
                version=new_version,
                stage="Production",
                archive_existing_versions=True,
            )
            logger.info("✅ Version %s promoted to Production!", new_version)

            # Add description / tag
            self.client.update_model_version(
                name=REGISTERED_MODEL_NAME,
                version=new_version,
                description=f"Auto-promoted by drift pipeline. {PROMOTION_METRIC}={new_metric:.4f}",
            )
            self.client.set_model_version_tag(
                name=REGISTERED_MODEL_NAME,
                version=new_version,
                key="promoted_by",
                value="airflow_drift_pipeline",
            )
            return True, new_version
        else:
            # Move challenger to Archived
            self.client.transition_model_version_stage(
                name=REGISTERED_MODEL_NAME,
                version=new_version,
                stage="Archived",
            )
            logger.info("Champion retained. Challenger archived as version %s.", new_version)
            return False, None

    def _get_production_metric(self) -> float:
        try:
            prod_versions = self.client.get_latest_versions(
                REGISTERED_MODEL_NAME, stages=["Production"]
            )
            if not prod_versions:
                return 0.0
            prod_run_id = prod_versions[0].run_id
            prod_run = self.client.get_run(prod_run_id)
            return prod_run.data.metrics.get(PROMOTION_METRIC, 0.0)
        except Exception as e:
            logger.warning("Could not fetch champion metric: %s", e)
            return 0.0

    def _archive_production(self):
        try:
            prod_versions = self.client.get_latest_versions(
                REGISTERED_MODEL_NAME, stages=["Production"]
            )
            for v in prod_versions:
                self.client.transition_model_version_stage(
                    name=REGISTERED_MODEL_NAME,
                    version=v.version,
                    stage="Archived",
                )
                logger.info("Archived previous Production version %s", v.version)
        except Exception as e:
            logger.warning("Archive step failed: %s", e)
