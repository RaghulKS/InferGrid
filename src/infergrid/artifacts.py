"""Integrity and format checks for operator-provisioned, immutable model files."""

import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

from infergrid.contracts import InputArtifact, ModelManifest


def safe_path(root: str | Path, relative: str) -> Path:
    root = Path(root).resolve(strict=True)
    if (
        not relative
        or "\\" in relative
        or PurePosixPath(relative).is_absolute()
        or PureWindowsPath(relative).drive
        or ".." in PurePosixPath(relative).parts
    ):
        raise ValueError("artifact path must be relative and contain no traversal")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("artifact must be a file inside the approved root")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_payload(spec: InputArtifact, root: str | Path, width: int) -> dict:
    from zipfile import BadZipFile

    try:
        return _input_payload(spec, root, width)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        message = str(exc).replace(str(Path(root).resolve()), "<artifact-root>")
        raise ValueError(f"input artifact rejected: {message}") from exc


def _input_payload(spec: InputArtifact, root: str | Path, width: int) -> dict:
    """Resolve only immutable, bounded, numeric NPZ inputs from the approved root."""
    from zipfile import ZipFile

    import numpy as np

    path = safe_path(root, spec.path)
    if path.stat().st_size != spec.size_bytes or sha256_file(path) != spec.sha256:
        raise ValueError("input artifact integrity mismatch")
    with ZipFile(path) as archive:
        if [item.filename for item in archive.infolist()] != ["inputs.npy"] or sum(
            item.file_size for item in archive.infolist()
        ) > 4_000_000:
            raise ValueError("input artifact requires inputs.npy, at most 4 MB expanded")
        with archive.open("inputs.npy") as stream:
            version = np.lib.format.read_magic(stream)
            if version not in {(1, 0), (2, 0)}:
                raise ValueError("unsupported input NPY header version")
            reader = (
                np.lib.format.read_array_header_1_0
                if version == (1, 0)
                else np.lib.format.read_array_header_2_0
            )
            shape, _, dtype = reader(stream)
            if (
                dtype.kind not in "fiu"
                or len(shape) != 2
                or shape[1] != width
                or not 1 <= shape[0] <= 256
                or shape[0] * shape[1] * dtype.itemsize > 4_000_000
            ):
                raise ValueError(
                    "input artifact header exceeds bounded numeric tensor specification"
                )
    with np.load(path, allow_pickle=False) as archive:
        array = archive["inputs"]
        if (
            array.dtype.kind not in "fiu"
            or array.ndim != 2
            or array.shape[1] != width
            or not 1 <= len(array) <= 256
            or not np.isfinite(array).all()
        ):
            raise ValueError("input artifact requires a finite numeric tensor with 1..256 rows")
        array = array.astype(np.float32)
        if not np.isfinite(array).all():
            raise ValueError("input artifact exceeds float32 range")
        return {"inputs": array.tolist()}


def verify_integrity(manifest: ModelManifest, root: str | Path) -> Path:
    try:
        path = safe_path(root, manifest.path)
        if path.stat().st_size != manifest.size_bytes:
            raise ValueError("artifact size mismatch")
        if sha256_file(path) != manifest.sha256:
            raise ValueError("artifact checksum mismatch")
        return path
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"artifact cannot be accessed: {exc}") from exc


def validate_onnx_structure(path: Path) -> None:
    import onnx

    model = onnx.load_model(path, load_external_data=False)
    # Single-file artifacts keep every byte covered by the manifest digest.
    for tensor in _onnx_tensors(model):
        if tensor.data_location == onnx.TensorProto.EXTERNAL or tensor.external_data:
            raise ValueError("ONNX external data is unsupported; use a self-contained model")
    onnx.checker.check_model(model, full_check=True)


def _onnx_tensors(message):
    if message.DESCRIPTOR.full_name == "onnx.TensorProto":
        yield message
        return
    for field, value in message.ListFields():
        if field.message_type is not None:
            for child in value if field.is_repeated else [value]:
                yield from _onnx_tensors(child)


def validate_snapshot(path: Path, root: str | Path) -> dict:
    if path.stat().st_size > 4_000_000:
        raise ValueError("snapshot index is too large")
    index = json.loads(path.read_text(encoding="utf-8"))
    if set(index) != {"model", "files"} or not isinstance(index["model"], str):
        raise ValueError("snapshot index requires model and files")
    if not isinstance(index["files"], list) or not 1 <= len(index["files"]) <= 10000:
        raise ValueError("snapshot files must be a bounded list")
    weights = False
    seen = set()
    for entry in index["files"]:
        if set(entry) != {"path", "sha256", "size_bytes"}:
            raise ValueError("invalid snapshot file entry")
        item = safe_path(root, entry["path"])
        if item.suffix not in {".json", ".txt", ".safetensors", ".model", ".tiktoken"}:
            raise ValueError("snapshot contains unsupported or unsafe serialization")
        if entry["path"] in seen:
            raise ValueError("duplicate snapshot file")
        seen.add(entry["path"])
        if item.stat().st_size != entry["size_bytes"] or sha256_file(item) != entry["sha256"]:
            raise ValueError("snapshot file integrity mismatch")
        weights |= item.suffix == ".safetensors"
    if not weights:
        raise ValueError("snapshot must contain safetensors weights")
    return index


def validate_manifest(
    manifest: ModelManifest, root: str | Path, *, check_quality=True
) -> ModelManifest:
    """Reject before registry admission; smoke execution must actually succeed."""
    from infergrid.runtimes import load_runtime

    try:
        path = verify_integrity(manifest, root)
        if manifest.runtime == "onnx":
            if path.suffix != ".onnx":
                raise ValueError("ONNX runtime requires .onnx")
            validate_onnx_structure(path)
        elif manifest.runtime == "reference" and path.suffix != ".npz":
            raise ValueError("reference runtime requires a safe .npz artifact")
        elif manifest.runtime == "vllm":
            validate_snapshot(path, root)
        runtime = load_runtime(manifest, root)
        try:
            payload = (
                {"prompt": "Hello", "max_tokens": 1}
                if manifest.runtime == "vllm"
                else {"inputs": [[0.0] * manifest.input_width]}
            )
            runtime.infer_batch([payload])
            if manifest.numerical_gate and check_quality:
                import numpy as np

                gate = manifest.numerical_gate
                if manifest.runtime == "vllm":
                    raise ValueError("numerical tensor gates require a tensor runtime")
                expected: np.ndarray = np.asarray(gate.expected, dtype=np.float32)
                actual = np.asarray(runtime.infer_batch([{"inputs": gate.inputs}])[0]["outputs"])
                if actual.shape != expected.shape or not np.isfinite(expected).all():
                    raise ValueError("numerical gate expected output shape is invalid")
                if np.max(np.abs(actual - expected)) > gate.max_abs_error:
                    raise ValueError("numerical deployment gate failed")
        finally:
            runtime.close()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"artifact validation failed: {type(exc).__name__}: {exc}") from exc
    return manifest
