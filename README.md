# Automated MLOps Pipeline — Credit Risk

> **Python · MLflow · Apache Airflow · AWS S3 · Docker**

Eliminates manual retraining — Airflow DAGs auto-trigger on data drift, full ingest-to-registry in under 12 min on 500K records. Tracks 30+ experiments in MLflow; Dockerised stack ensures identical results across dev and production.

---

## Architecture

```
S3 (raw CSV)
    │
    ▼
[Airflow DAG]
    │
    ├── ingest_data          ← Stream-download from S3, schema validate
    │
    ├── detect_drift         ← PSI + KS-test vs reference distribution
    │       │
    │   ┌───┴────────────┐
    │ drifted?          no drift
    │   │                │
    ├── preprocess      skip_retrain
    ├── retrain_model        ← XGBoost + MLflow experiment logging
    ├── evaluate_and_register← Champion vs Challenger, auto-promote
    └── push_to_s3           ← Archive artifacts, drift report, model card
```

---

## Project Structure

```
mlops-credit-risk/
├── dags/
│   └── credit_risk_pipeline.py   # Main Airflow DAG
├── src/
│   ├── data/
│   │   ├── ingestion.py          # S3 → local, schema validation
│   │   ├── drift.py              # PSI + KS drift detection
│   │   └── preprocessing.py     # Feature engineering, splits
│   ├── models/
│   │   ├── trainer.py            # XGBoost + MLflow logging
│   │   └── registry.py          # Champion/Challenger promotion
│   └── utils/
│       └── s3_utils.py           # Artifact archiving
├── docker/
│   └── Dockerfile.mlflow
├── tests/
│   └── test_drift.py
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Quick Start

### 1. Clone and configure

```bash
git clone https://github.com/YOUR_USERNAME/mlops-credit-risk.git
cd mlops-credit-risk

cp .env.example .env
# Edit .env — add your AWS keys, S3 bucket name, and Fernet key
```

Generate a Fernet key for Airflow:
```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

### 2. Start the stack

```bash
docker compose up --build -d
```

| Service           | URL                      | Credentials       |
|-------------------|--------------------------|-------------------|
| Airflow UI        | http://localhost:8080    | admin / admin     |
| MLflow UI         | http://localhost:5000    | —                 |

### 3. Upload sample data to S3

```bash
aws s3 cp your_credit_data.csv s3://your-bucket/raw/credit_data.csv
```

### 4. Trigger the DAG

Either wait for the daily schedule, or trigger manually in the Airflow UI:  
**DAGs → credit_risk_pipeline → Trigger DAG**

### 5. Install locally (for development)

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## How Drift Detection Works

Each run computes two statistics per feature vs the reference distribution saved after initial training:

| Metric | Threshold | Meaning |
|--------|-----------|---------|
| PSI (Population Stability Index) | > 0.2 | Significant distribution shift |
| KS p-value | < 0.05 | Statistically significant difference |

If **any** monitored feature triggers either threshold, `detect_drift` branches to full retraining.

---

## MLflow Experiment Tracking

Every run logs:
- All XGBoost hyperparameters
- Train / val / test metrics (AUC-ROC, PR-AUC, F1, Precision, Recall)
- Feature importance chart (top 20)
- SHAP summary plot
- Confusion matrix
- Classification report JSON
- Drift score tag

View at http://localhost:5000 → **Experiments → credit-risk-xgb**

---

## Model Promotion Logic

New model is registered in MLflow Model Registry as **Staging**.  
It is promoted to **Production** only if:

```
new_model.test_roc_auc >= champion.test_roc_auc + 0.001
```

Otherwise it is archived and the current Production model remains.

---

## Running Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `AWS_ACCESS_KEY_ID` | AWS credentials |
| `AWS_SECRET_ACCESS_KEY` | AWS credentials |
| `S3_BUCKET` | Bucket for data + artifacts |
| `MLFLOW_TRACKING_URI` | MLflow server URL |
| `AIRFLOW_FERNET_KEY` | Fernet key for Airflow secrets |

---

## License

MIT
