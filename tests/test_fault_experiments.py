"""Evidence-accounting tests; actual subprocess experiments run separately."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "fault_experiments", ROOT / "scripts/fault_experiments.py"
)
faults = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(faults)


def test_accounting_counts_unique_ids_and_single_publications():
    jobs = [{"id": "a", "state": "succeeded", "attempts": 2, "events": [{"kind": "succeeded"}]}]
    result = faults.measurements(
        ["a", "a", "lost"], jobs, [{"ok": True}, {"ok": False}, {"ok": True}]
    )
    assert result["unique_accepted"] == 2
    assert result["lost_jobs"] == 1
    assert result["execution_attempts"] == 2
    assert result["accepted_result_publications"] == 1
    assert result["duplicate_valid_publications"] == 0
    assert result["extra_lease_attempts"] == 1
    assert result["duplicate_kernel_executions"] is None
    assert result["observed_readiness_availability"] == pytest.approx(2 / 3)


def test_accounting_exposes_duplicate_result_publications_and_unfinished_jobs():
    jobs = [
        {
            "id": "a",
            "state": "running",
            "attempts": 3,
            "events": [{"kind": "succeeded"}, {"kind": "succeeded"}],
        }
    ]
    result = faults.measurements(["a"], jobs, [])
    assert result["duplicate_valid_publications"] == 1
    assert result["unfinished_jobs"] == ["a"]
    assert result["observed_readiness_availability"] is None


def test_large_results_keep_shape_and_digest_without_embedding_payload():
    job = {
        "id": "large",
        "state": "succeeded",
        "result": {"outputs": [[0.5]] * 128},
        "request": {"payload": {"inputs": [[1.0]]}},
    }
    result = faults.job_summary(job, [])
    assert result["result"] is None
    assert result["result_shape"] == [128, 1]
    assert len(result["result_sha256"]) == 64
    assert "request" not in result


def test_matrix_does_not_claim_fixture_gpu_faults():
    assert len(faults.SCENARIOS) == len(set(faults.SCENARIOS)) == 17
    assert "bounded_cpu_memory_pressure" in faults.SCENARIOS
    assert "gpu_oom" not in faults.SCENARIOS
    assert "pod_deletion" not in faults.SCENARIOS


def test_targeted_reruns_preserve_other_retained_scenarios(tmp_path):
    for name in ("worker_death", "stale_publication"):
        report = {
            "scenario": name,
            "passed": True,
            "jobs": [],
            "metrics": {"accepted_ids": []},
            "independent_readiness_probes": [{"ok": True}],
            "provenance": {
                "timestamp_utc": "recorded-run",
                "executed_service_snapshot_sha256": "a" * 64,
            },
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(report))
    results = faults.retained_results(tmp_path)
    assert {r["scenario"] for r in results} == {"worker_death", "stale_publication"}
    assert all(r["service_source_sha256"] == "a" * 64 for r in results)
    restored = json.loads((tmp_path / "worker_death.json").read_text())
    assert restored["metrics"]["ready_probe_attempts"] == 1


def test_external_gpu_fault_requires_actual_cuda_and_healthy_recovery(tmp_path):
    path = tmp_path / "benchmarks/results/gpu/worker-oom/gpu-worker-oom.json"
    path.parent.mkdir(parents=True)
    report = {
        "passed": True,
        "allocation_kernel_cuda": False,
        "cuda_oom_observed": True,
        "fault_state": "failed",
        "attempts": 2,
        "healthy_next_job_state": "succeeded",
        "lost_jobs": 0,
    }
    path.write_text(json.dumps(report))
    assert faults.external_gpu_fault(tmp_path) is None
    report["allocation_kernel_cuda"] = True
    path.write_text(json.dumps(report))
    evidence = faults.external_gpu_fault(tmp_path)
    assert evidence["attempts"] == 2 and len(evidence["sha256"]) == 64
