import importlib.util
from pathlib import Path


def test_logical_scheduler_drains_without_oversubscribing():
    spec = importlib.util.spec_from_file_location(
        "scheduler_experiment", Path(__file__).parents[1] / "scripts" / "scheduler_experiment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_policy("locality", count=6)
    assert result["completed"] == 6
    assert len(result["placements"]) == 6
    assert result["physical_gpus"] == 0 and result["simulation"]
