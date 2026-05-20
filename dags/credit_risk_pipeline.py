"""
Credit Risk MLOps Pipeline DAG
Auto-triggers on data drift detection. Full ingest-to-registry in <12 min on 500K records.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.dummy import DummyOperator
from airflow.utils.dates import days_ago
import logging

logger = logging.getLogger(__name__)

default_args = {
    "owner": "mlops-team",
    "depends_on_past": False,
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}

# ── Task functions ────────────────────────────────────────────────────────────

def ingest_data(**context):
    """Pull latest credit data from S3 and validate schema."""
    from src.data.ingestion import S3Ingester
    ingester = S3Ingester()
    record_count = ingester.run()
    context["ti"].xcom_push(key="record_count", value=record_count)
    logger.info("Ingested %d records", record_count)


def detect_drift(**context):
    """Run PSI / KS-test drift detection. Branch on result."""
    from src.data.drift import DriftDetector
    detector = DriftDetector()
    drift_score, drifted = detector.run()
    context["ti"].xcom_push(key="drift_score", value=drift_score)
    context["ti"].xcom_push(key="drifted", value=drifted)
    logger.info("Drift score: %.4f | Drift detected: %s", drift_score, drifted)
    return "retrain_model" if drifted else "skip_retrain"


def preprocess_data(**context):
    """Feature engineering + train/val/test split."""
    from src.data.preprocessing import Preprocessor
    Preprocessor().run()


def retrain_model(**context):
    """Train XGBoost model, log everything to MLflow."""
    from src.models.trainer import CreditRiskTrainer
    import mlflow

    drift_score = context["ti"].xcom_pull(key="drift_score", task_ids="detect_drift")

    with mlflow.start_run(tags={"trigger": "drift", "drift_score": str(drift_score)}):
        trainer = CreditRiskTrainer()
        metrics = trainer.train()
        mlflow.log_metrics(metrics)
        mlflow.log_param("triggered_by", "airflow_dag")
        run_id = mlflow.active_run().info.run_id

    context["ti"].xcom_push(key="mlflow_run_id", value=run_id)
    logger.info("Training complete. MLflow run_id=%s | Metrics=%s", run_id, metrics)


def evaluate_and_register(**context):
    """Compare new model vs production champion. Register if better."""
    from src.models.registry import ModelRegistry
    run_id = context["ti"].xcom_pull(key="mlflow_run_id", task_ids="retrain_model")
    registry = ModelRegistry()
    registered, version = registry.promote_if_better(run_id)
    if registered:
        logger.info("🚀 New model registered as version %s", version)
    else:
        logger.info("Current champion retained.")


def push_to_s3(**context):
    """Archive artifacts, data snapshots, and model card to S3."""
    from src.utils.s3_utils import S3Archiver
    S3Archiver().archive_run(
        run_id=context["ti"].xcom_pull(key="mlflow_run_id", task_ids="retrain_model")
    )


# ── DAG definition ────────────────────────────────────────────────────────────

with DAG(
    dag_id="credit_risk_pipeline",
    default_args=default_args,
    description="Auto-retrain credit risk model on data drift",
    schedule_interval="@daily",
    start_date=days_ago(1),
    catchup=False,
    tags=["credit-risk", "mlops", "auto-retrain"],
) as dag:

    start = DummyOperator(task_id="start")

    ingest = PythonOperator(
        task_id="ingest_data",
        python_callable=ingest_data,
    )

    drift_check = BranchPythonOperator(
        task_id="detect_drift",
        python_callable=detect_drift,
    )

    skip_retrain = DummyOperator(task_id="skip_retrain")

    preprocess = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data,
    )

    train = PythonOperator(
        task_id="retrain_model",
        python_callable=retrain_model,
    )

    evaluate = PythonOperator(
        task_id="evaluate_and_register",
        python_callable=evaluate_and_register,
    )

    archive = PythonOperator(
        task_id="push_to_s3",
        python_callable=push_to_s3,
    )

    end = DummyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    # Pipeline topology
    start >> ingest >> drift_check
    drift_check >> skip_retrain >> end
    drift_check >> preprocess >> train >> evaluate >> archive >> end
