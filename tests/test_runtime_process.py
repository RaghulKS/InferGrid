import pytest

from infergrid.runtime_process import RuntimeProcess


@pytest.mark.parametrize(
    "category,expected",
    [("ValueError", ValueError), ("Fail", RuntimeError), ("OutOfMemoryError", RuntimeError)],
)
def test_child_error_categories_preserve_retry_classification(category, expected):
    class Pipe:
        def poll(self, timeout):
            return True

        def recv(self):
            return False, (category, "controlled failure")

    runtime = RuntimeProcess.__new__(RuntimeProcess)
    runtime.timeout_s = 0.01
    runtime.pipe = Pipe()
    with pytest.raises(expected, match="controlled failure"):
        runtime.receive(timeout_s=10)


def test_dead_runtime_is_closed_and_reloaded(tmp_path):
    from infergrid.compression import prepare_models
    from infergrid.contracts import ModelManifest

    root = tmp_path / "artifacts"
    prepare_models(root, reference_only=True)
    manifest = ModelManifest.model_validate_json((root / "reference.manifest.json").read_text())
    runtime = RuntimeProcess(manifest, root, "CPUExecutionProvider")
    runtime.process.kill()
    runtime.process.join(3)
    with pytest.raises(RuntimeError, match="connection lost"):
        runtime.infer_batch([{"inputs": [[1, 2, 3, 4]]}])
    assert runtime.closed and not runtime.process.is_alive()
    assert runtime.pipe.closed
    runtime.close()
