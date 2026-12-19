"""S3 options (``grid_doctor.io._options``)."""

from __future__ import annotations

import json
from pathlib import Path

from grid_doctor.io._options import get_s3_options


class TestGetS3Options:
    def test_reads_secrets(self, tmp_path: Path) -> None:
        creds = tmp_path / "creds.json"
        creds.write_text(json.dumps({"accessKey": "AK", "secretKey": "SK"}))
        options = get_s3_options("https://s3.example.com", creds)
        assert options["endpoint_url"] == "https://s3.example.com"
        assert options["key"] == "AK"
        assert options["secret"] == "SK"

    def test_merges_extra_kwargs(self, tmp_path: Path) -> None:
        creds = tmp_path / "creds.json"
        creds.write_text(json.dumps({"accessKey": "AK", "secretKey": "SK"}))
        options = get_s3_options("https://s3.example.com", creds, region="eu")
        assert options["region"] == "eu"
