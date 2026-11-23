"""Reproducible ONNX quantization and quality measurements on held-out inputs."""

import io
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np

from infergrid.artifacts import sha256_file, validate_manifest
from infergrid.contracts import ModelManifest, NumericalGate
from infergrid.runtimes import load_runtime


def manifest_for(path: Path, *, model_id: str, version: str, runtime="onnx", precision="fp32"):
    return ModelManifest(
        id=model_id,
        version=version,
        runtime=runtime,
        path=path.name,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        precision=precision,
        input_width=4,
        output_width=3,
        memory_mb=16,
        accelerator="cpu",
        license="MIT (generated model); CC-BY-4.0 (Iris data)",
        provenance="sklearn.datasets.load_iris; deterministic stratified split, seed=42",
    )


def quantize_onnx(source: Path, dynamic: Path, static: Path, calibration: np.ndarray):
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    if len(calibration) == 0 or not np.isfinite(calibration).all():
        raise ValueError("calibration requires finite representative samples")
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get("INFERGRID_ORT_THREADS", "1"))
    options.inter_op_num_threads = 1
    name = (
        ort.InferenceSession(str(source), sess_options=options, providers=["CPUExecutionProvider"])
        .get_inputs()[0]
        .name
    )

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.samples = iter([{name: row[None].astype(np.float32)} for row in calibration])

        def get_next(self):
            return next(self.samples, None)

    quantize_dynamic(str(source), str(dynamic), weight_type=QuantType.QInt8)
    quantize_static(
        str(source),
        str(static),
        Reader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )


def evaluate(root: Path, manifests: list[ModelManifest], inputs, labels, baseline, repetitions=10):
    """Inputs are held out, not calibration data; initialization and warmup are separate."""
    if repetitions < 1 or len(inputs) < 1 or len(inputs) != len(labels):
        raise ValueError("evaluation requires matching inputs/labels and positive repetitions")
    from importlib.metadata import version

    import onnxruntime as ort

    records = []
    for manifest in manifests:
        validate_manifest(manifest, root, check_quality=False)
        start = time.perf_counter()
        runtime = load_runtime(manifest, root)
        load_s = time.perf_counter() - start
        payload = {"inputs": np.asarray(inputs).tolist()}
        try:
            runtime.infer_batch([payload])
            timings = []
            for _ in range(repetitions):
                start = time.perf_counter()
                output = runtime.infer_batch([payload])[0]["outputs"]
                timings.append(time.perf_counter() - start)
            output = np.asarray(output)
        finally:
            runtime.close()
        records.append(
            {
                "model": manifest.id,
                "version": manifest.version,
                "sha256": manifest.sha256,
                "precision": manifest.precision,
                "artifact_bytes": manifest.size_bytes,
                "load_seconds": load_s,
                "accuracy": float(np.mean(output.argmax(axis=1) == labels)),
                "max_abs_error_vs_sklearn_fp32": float(np.max(np.abs(output - baseline))),
                "latency_seconds": timings,
                "p50_seconds": float(np.percentile(timings, 50)),
                "p95_seconds": float(np.percentile(timings, 95)),
                "p99_seconds": float(np.percentile(timings, 99)),
                "samples_per_second": len(inputs) * repetitions / sum(timings),
                "provider": "CPUExecutionProvider",
                "ort_threads": runtime.threads,
            }
        )
        # A 5-point probability fidelity budget is explicit, even if INT8 fails it.
        records[-1]["quality_gate"] = {
            "max_abs_error_limit": 0.05,
            "passed": records[-1]["max_abs_error_vs_sklearn_fp32"] <= 0.05,
        }
    try:
        commit = (
            os.environ.get("INFERGRID_COMMIT")
            or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        )
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (subprocess.SubprocessError, FileNotFoundError):
        commit = os.environ.get("INFERGRID_COMMIT", "unavailable")
        dirty = None
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "commit": commit,
        "working_tree_dirty": dirty,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "gpu_count": 0,
        },
        "versions": {
            **{name: version(name) for name in ("numpy", "onnx", "scikit-learn")},
            "onnxruntime": ort.__version__,
        },
        "dataset": {
            "name": "Iris",
            "source": "sklearn.datasets.load_iris",
            "seed": 42,
            "train_samples": 90,
            "calibration_samples": 30,
            "test_samples": len(inputs),
        },
        "limitations": [
            "Tiny Iris model; not representative of production workloads.",
            "CPU-only, one ORT thread; no GPU or embedded-edge validation.",
            "Small-sample tail percentiles are unreliable; raw timings retained.",
            "Whole held-out split is one batch; throughput includes Python validation.",
        ],
        "results": records,
    }


def prepare_models(output: str | Path, *, reference_only=False, repetitions=10):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    reference = root / "reference.npz"
    if not reference.exists():
        rng = np.random.default_rng(42)
        with ZipFile(reference, "w", compression=ZIP_STORED) as archive:
            for name, array in (
                ("weights", rng.normal(size=(4, 3)).astype("<f4")),
                ("bias", np.zeros(3, dtype="<f4")),
            ):
                content = io.BytesIO()
                np.lib.format.write_array(content, array, version=(1, 0), allow_pickle=False)
                info = ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o600 << 16
                archive.writestr(info, content.getvalue())
    manifest = manifest_for(reference, model_id="reference", version="1", runtime="reference")
    manifest = manifest.model_copy(
        update={
            "license": "MIT",
            "provenance": "Generated linear softmax development model; numpy seed=42",
        }
    )
    validate_manifest(manifest, root)
    (root / "reference.manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    if reference_only:
        return {"manifests": [manifest.model_dump()]}

    from skl2onnx import to_onnx
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier

    data = load_iris()
    train_x, held_x, train_y, held_y = train_test_split(
        data.data.astype(np.float32),
        data.target,
        test_size=0.4,
        stratify=data.target,
        random_state=42,
    )
    calibration_x, test_x, _, test_y = train_test_split(
        held_x,
        held_y,
        test_size=0.5,
        stratify=held_y,
        random_state=42,
    )
    classifier = MLPClassifier(
        hidden_layer_sizes=(32,), activation="relu", solver="lbfgs", random_state=42, max_iter=2000
    )
    classifier.fit(train_x, train_y)
    model = to_onnx(
        classifier, train_x[:1], target_opset=17, options={id(classifier): {"zipmap": False}}
    )
    # ORT's released parser may lag ONNX's default IR; this graph uses no newer IR features.
    model.ir_version = 9
    model.graph.name = "infergrid_iris_mlp"
    source, dynamic, static = [
        root / name
        for name in ("iris-fp32.onnx", "iris-dynamic-int8.onnx", "iris-static-int8.onnx")
    ]
    encoded = model.SerializeToString()
    if source.exists() and source.read_bytes() != encoded:
        raise ValueError(
            "refusing to overwrite an existing different model; use a new output directory"
        )
    source.write_bytes(encoded)
    if not dynamic.exists() and not static.exists():
        quantize_onnx(source, dynamic, static, calibration_x)
    elif not dynamic.exists() or not static.exists():
        raise ValueError("incomplete quantized artifact set; use a fresh output directory")
    manifests = [
        manifest_for(path, model_id="iris", version=version, precision=precision)
        for path, version, precision in (
            (source, "fp32", "fp32"),
            (dynamic, "dynamic-int8", "int8"),
            (static, "static-int8", "int8"),
        )
    ]
    gate = NumericalGate(
        inputs=test_x.tolist(),
        expected=classifier.predict_proba(test_x).tolist(),
        max_abs_error=0.05,
    )
    manifests = [item.model_copy(update={"numerical_gate": gate}) for item in manifests]
    for item in manifests:
        (root / f"iris-{item.version}.manifest.json").write_text(
            item.model_dump_json(indent=2), encoding="utf-8"
        )
    report = evaluate(
        root, manifests, test_x, test_y, classifier.predict_proba(test_x), repetitions
    )
    (root / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(
        root / "evaluation-inputs.npz",
        inputs=test_x,
        labels=test_y,
        baseline=classifier.predict_proba(test_x),
    )
    return report
