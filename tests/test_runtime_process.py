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
