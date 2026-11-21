import json

import pytest
from prometheus_client import REGISTRY

from infergrid.metrics import load_benchmark_report


def test_report_metrics_export_measured_values_and_reject_invalid(tmp_path):
    report = tmp_path / "report.json"
    row = {
        "model": "test",
        "version": "fp32",
        "precision": "fp32",
        "p50_seconds": 0.12,
        "artifact_bytes": 2048,
        "accuracy": 0.9,
    }
    report.write_text(json.dumps({"results": [row]}))
    load_benchmark_report(report)
    labels = {"model": "test", "version": "fp32", "precision": "fp32"}
    assert REGISTRY.get_sample_value("infergrid_benchmark_artifact_bytes", labels) == 2048
    assert REGISTRY.get_sample_value("infergrid_benchmark_latency_seconds", labels) == 0.12
    row["p50_seconds"] = float("nan")
    report.write_text(json.dumps({"results": [row]}))
    with pytest.raises(ValueError):
        load_benchmark_report(report)
    assert REGISTRY.get_sample_value("infergrid_benchmark_latency_seconds", labels) == 0.12
