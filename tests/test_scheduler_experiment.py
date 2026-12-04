import importlib.util
from pathlib import Path

import pytest


@pytest.mark.parametrize("fleet_size", [3, 10, 100])
def test_logical_scheduler_drains_without_oversubscribing(fleet_size):
    spec = importlib.util.spec_from_file_location(
        "scheduler_experiment", Path(__file__).parents[1] / "scripts" / "scheduler_experiment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_policy("locality", count=6, fleet_size=fleet_size)
    assert result["completed"] == 6
    assert len(result["placements"]) == 6
    assert result["physical_gpus"] == 0 and result["simulation"]
    assert sum(result["placement_counts"].values()) == 6
    assert len(result["placement_counts"]) == fleet_size
    assert result["successful_claims"] == 6
    assert result["scheduler_calls"] >= 6
    assert 0 < result["placement_jain_fairness_all_descriptors"] <= 1
    assert all(0 <= sample["slot_utilization"] <= 1 for sample in result["samples"])
    assert all(0 <= sample["memory_utilization"] <= 1 for sample in result["samples"])
    assert all(row["fictional_service_s"] in (2, 6) for row in result["placements"])
    assert len(result["completions"]) == 6
