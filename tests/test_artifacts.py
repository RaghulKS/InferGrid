import hashlib
import json

import numpy as np
import pytest

from infergrid.artifacts import safe_path, validate_manifest, validate_snapshot
from infergrid.contracts import ModelManifest


def reference_manifest(root):
    path = root / "model.npz"
    np.savez(path, weights=np.eye(2, dtype=np.float32), bias=np.zeros(2, np.float32))
    return ModelManifest(
        id="test",
        version="1",
        runtime="reference",
        path=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        size_bytes=path.stat().st_size,
        input_width=2,
        output_width=2,
        license="MIT",
        provenance="test-generated",
    )


def test_valid_reference_and_corruption(tmp_path):
    manifest = reference_manifest(tmp_path)
    assert validate_manifest(manifest, tmp_path) == manifest
    path = tmp_path / manifest.path
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    with pytest.raises(ValueError, match="checksum"):
        validate_manifest(manifest, tmp_path)


@pytest.mark.parametrize("path", ["../secret", "/etc/passwd", "C:/secret", "a\\b", "a/../../b"])
def test_path_traversal_rejected(tmp_path, path):
    with pytest.raises(ValueError):
        safe_path(tmp_path, path)


def test_missing_size_and_numerical_shape_rejected(tmp_path):
    manifest = reference_manifest(tmp_path)
    with pytest.raises(ValueError, match="accessed"):
        validate_manifest(manifest.model_copy(update={"path": "missing.npz"}), tmp_path)
    with pytest.raises(ValueError, match="size"):
        validate_manifest(
            manifest.model_copy(update={"size_bytes": manifest.size_bytes + 1}), tmp_path
        )
    with pytest.raises(ValueError, match="shape"):
        validate_manifest(manifest.model_copy(update={"input_width": 3}), tmp_path)


def test_pickle_based_numpy_artifact_rejected(tmp_path):
    manifest = reference_manifest(tmp_path)
    path = tmp_path / manifest.path
    np.savez(path, weights=np.array([{"arbitrary": "object"}], dtype=object), bias=np.zeros(2))
    manifest = manifest.model_copy(
        update={
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }
    )
    with pytest.raises(ValueError, match="Object arrays"):
        validate_manifest(manifest, tmp_path)


def test_snapshot_rejects_pickle_and_traversal(tmp_path):
    for relative in ["../model.safetensors", "model.bin"]:
        (tmp_path / "model.bin").write_bytes(b"not-pickle-loaded")
        index = tmp_path / "index.json"
        index.write_text(
            json.dumps(
                {
                    "model": "small",
                    "files": [{"path": relative, "sha256": "0" * 64, "size_bytes": 17}],
                }
            )
        )
        with pytest.raises(ValueError):
            validate_snapshot(index, tmp_path)


def test_onnx_external_data_rejected(tmp_path):
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    weight = helper.make_tensor("weight", TensorProto.FLOAT, [2, 2], [1.0, 0, 0, 1.0])
    weight.ClearField("float_data")
    weight.data_location = TensorProto.EXTERNAL
    weight.external_data.add(key="location", value="../../private.bin")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weight"], ["output"])],
        "external",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 2])],
        [weight],
    )
    path = tmp_path / "external.onnx"
    path.write_bytes(
        helper.make_model(
            graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
        ).SerializeToString()
    )
    manifest = reference_manifest(tmp_path).model_copy(
        update={
            "runtime": "onnx",
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }
    )
    with pytest.raises(ValueError, match="external data"):
        validate_manifest(manifest, tmp_path)
