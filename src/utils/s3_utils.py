"""
Archive pipeline artifacts, data snapshots, and model cards to S3.
"""

import os
import json
import boto3
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class S3Archiver:
    def __init__(self):
        self.bucket = os.getenv("S3_BUCKET", "credit-risk-mlops")
        self.s3 = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_REGION", "us-east-1"),
        )

    def archive_run(self, run_id: str):
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        prefix = f"runs/{timestamp}_{run_id[:8]}"

        files_to_upload = [
            Path("artifacts/feature_importance.png"),
            Path("artifacts/shap_summary.png"),
            Path("artifacts/confusion_matrix.png"),
            Path("artifacts/classification_report.json"),
            Path("data/drift_report.json"),
        ]

        for path in files_to_upload:
            if path.exists():
                key = f"{prefix}/{path.name}"
                self.s3.upload_file(str(path), self.bucket, key)
                logger.info("Uploaded %s → s3://%s/%s", path.name, self.bucket, key)

        # Write run manifest
        manifest = {
            "run_id": run_id,
            "timestamp": timestamp,
            "archived_files": [str(p) for p in files_to_upload if p.exists()],
        }
        manifest_key = f"{prefix}/manifest.json"
        self.s3.put_object(
            Bucket=self.bucket,
            Key=manifest_key,
            Body=json.dumps(manifest, indent=2),
        )
        logger.info("Manifest → s3://%s/%s", self.bucket, manifest_key)
