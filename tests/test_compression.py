from zipfile import ZipFile

import numpy as np
import pytest

from infergrid.artifacts import validate_manifest
from infergrid.compression import prepare_models
from infergrid.contracts import ModelManifest


def test_reference_prep_needs_only_numpy(tmp_path):
    result = prepare_models(tmp_path, reference_only=True)
    assert result["manifests"][0]["runtime"] == "reference"
    before = (tmp_path / "reference.npz").read_bytes()
    prepare_models(tmp_path, reference_only=True)
    assert (tmp_path / "reference.npz").read_bytes() == before
    second = tmp_path / "second"
    prepare_models(second, reference_only=True)
    assert (second / "reference.npz").read_bytes() == before
    with ZipFile(second / "reference.npz") as archive:
        assert all(item.date_time == (1980, 1, 1, 0, 0, 0) for item in archive.infolist())
        assert all(item.create_system == 3 for item in archive.infolist())


def test_iris_onnx_quantization_and_heldout_quality(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("skl2onnx")
    report = prepare_models(tmp_path, repetitions=2)
    assert report["dataset"]["test_samples"] == 30
    assert len(report["results"]) == 3
    for result in report["results"]:
        assert result["accuracy"] >= 0.8
        assert result["samples_per_second"] > 0
        assert result["provider"] == "CPUExecutionProvider"
        assert np.isfinite(result["max_abs_error_vs_sklearn_fp32"])
    assert report["results"][0]["max_abs_error_vs_sklearn_fp32"] < 0.001
    assert report["results"][0]["quality_gate"]["passed"]
    # CPU instruction sets can change INT8 numerical drift; preserve the measured gate.
    for result in report["results"][1:]:
        assert result["quality_gate"]["passed"] == (
            result["max_abs_error_vs_sklearn_fp32"] <= result["quality_gate"]["max_abs_error_limit"]
        )
    for result in report["results"]:
        manifest = ModelManifest.model_validate_json(
            (tmp_path / f"iris-{result['version']}.manifest.json").read_text()
        )
        if result["quality_gate"]["passed"]:
            validate_manifest(manifest, tmp_path)
        else:
            with pytest.raises(ValueError, match="numerical deployment gate"):
                validate_manifest(manifest, tmp_path)
    with np.load(tmp_path / "evaluation-inputs.npz", allow_pickle=False) as inputs:
        assert inputs["inputs"].shape == (30, 4)
