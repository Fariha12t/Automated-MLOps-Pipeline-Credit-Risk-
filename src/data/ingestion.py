"""
S3 data ingestion for credit risk pipeline.
Streams data in chunks for memory efficiency on 500K+ records.
"""

import os
import boto3
import pandas as pd
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

RAW_DATA_PATH = Path("data/raw")
SCHEMA = {
    "loan_amnt": float,
    "funded_amnt": float,
    "term": str,
    "int_rate": float,
    "grade": str,
    "emp_length": str,
    "home_ownership": str,
    "annual_inc": float,
    "loan_status": str,         # target variable
    "dti": float,
    "delinq_2yrs": float,
    "fico_range_low": float,
    "fico_range_high": float,
    "open_acc": float,
    "pub_rec": float,
    "revol_bal": float,
    "revol_util": float,
    "total_acc": float,
    "purpose": str,
}


class S3Ingester:
    """Download raw credit data from S3, validate schema, save locally."""

    def __init__(
        self,
        bucket: Optional[str] = None,
        key: Optional[str] = None,
        chunk_size: int = 50_000,
    ):
        self.bucket = bucket or os.getenv("S3_BUCKET", "credit-risk-mlops")
        self.key = key or os.getenv("S3_DATA_KEY", "raw/credit_data.csv")
        self.chunk_size = chunk_size
        self.s3 = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_REGION", "us-east-1"),
        )

    def run(self) -> int:
        """Download, validate, and save raw data. Returns record count."""
        RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)
        local_path = RAW_DATA_PATH / "credit_data.csv"

        logger.info("Downloading s3://%s/%s", self.bucket, self.key)
        self.s3.download_file(self.bucket, self.key, str(local_path))

        record_count = self._validate_and_count(local_path)
        logger.info("Schema valid. Records: %d", record_count)
        return record_count

    def _validate_and_count(self, path: Path) -> int:
        total = 0
        for chunk in pd.read_csv(path, chunksize=self.chunk_size, low_memory=False):
            missing = set(SCHEMA.keys()) - set(chunk.columns)
            if missing:
                raise ValueError(f"Schema mismatch — missing columns: {missing}")
            total += len(chunk)
        return total
