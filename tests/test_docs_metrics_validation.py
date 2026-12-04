"""Guardrails for offline docs and observed-series alert fixture accounting."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


docs = load("validate_docs")
metrics = load("metrics_validate")


def test_markdown_detects_broken_local_links_and_unclosed_fences(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("# Guide\n[missing](missing.md)\n```python\nprint('open')\n")
    errors = docs.check_markdown(path, tmp_path)
    assert any("missing link" in error for error in errors)
    assert any("unclosed code fence" in error for error in errors)


def test_markdown_anchor_check_ignores_code_headings_and_preserves_duplicate_ids(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text(
        "# Public\n# Public\n```sh\n# Not a heading\n```\n[ok](#public-1)\n[bad](#not-a-heading)\n"
    )
    errors = docs.check_markdown(path, tmp_path)
    assert len(errors) == 1 and "not-a-heading" in errors[0]


def test_docs_check_detects_actual_public_limit_drift(tmp_path):
    shutil.copytree(ROOT / "src", tmp_path / "src")
    (tmp_path / "docs").mkdir()
    shutil.copyfile(ROOT / "docs/flows.md", tmp_path / "docs/flows.md")
    store = tmp_path / "src/infergrid/store.py"
    store.write_text(store.read_text().replace("array.shape[0] <= 256", "array.shape[0] <= 128"))
    assert any("tensor_rows" in error for error in docs.check_contracts(tmp_path))


def test_metric_parser_respects_labels_and_does_not_invent_missing_data():
    text = (
        "# TYPE outcome_total counter\n"
        'outcome_total{outcome="failed"} 2\n'
        'outcome_total{outcome="succeeded"} 8\n'
    )
    assert metrics.value(text, "outcome_total", {"outcome": "failed"}) == 2
    assert metrics.value(text, "outcome_total", {"outcome": "expired"}) == 0


def test_alert_fixtures_label_virtual_time_and_gpu_negative_control(tmp_path):
    snapshots = {
        "actual": 'infergrid_jobs{state="queued"} 101\ninfergrid_lease_expirations_total 12\n'
    }
    provenance = metrics.alert_fixture(tmp_path, snapshots, ROOT / "deploy/monitoring/alerts.yaml")
    fixture = json.loads((tmp_path / "alert-tests.json").read_text())
    assert "synthetic" in provenance["timing"]
    gpu = next(
        test
        for test in fixture["tests"][0]["alert_rule_test"]
        if test["alertname"] == "InferGridGpuMemoryPressure"
    )
    assert gpu["exp_alerts"] == []
    assert provenance["expected_cpu_alerts"] == 7


def test_gpu_fixture_uses_peak_actual_trace_frame_and_keeps_source_digest(tmp_path):
    path = tmp_path / "actual-device.json"
    path.write_text(
        json.dumps(
            {
                "gpu_count": 1,
                "samples": [{"used_bytes": 5, "free_bytes": 5}, {"used_bytes": 8, "free_bytes": 2}],
            }
        )
    )
    sample = metrics.gpu_trace_sample(path)
    assert sample["pressure_ratio"] == 0.8
    assert sample["used_bytes"] == 8
    assert sample["sample_count"] == 2
    assert len(sample["source_sha256"]) == 64


def test_dashboard_queries_require_prometheus_success(tmp_path):
    (tmp_path / "dashboard.json").write_text(
        json.dumps(
            {"panels": [{"title": "measured", "targets": [{"expr": "actual_counter_total"}]}]}
        )
    )

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"status": "error", "error": "invalid query"}

    class Client:
        def get(self, *args, **kwargs):
            return Response()

    with pytest.raises(ValueError, match="query rejected"):
        metrics.dashboard_queries(Client(), tmp_path)


def test_retained_alert_fixture_uses_current_rules_and_durable_completion_counter():
    actual = (ROOT / "deploy/monitoring/alerts.yaml").read_text()
    retained = ROOT / "benchmarks/results/observability/current/alerts.yaml"
    assert retained.read_text() == actual
    error_rule = actual.split("alert: InferGridErrorRate", 1)[1].split("- alert:", 1)[0]
    assert "infergrid_job_completions_total" in error_rule
    assert 'infergrid_requests_total{outcome="failed"}' not in error_rule
