import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "import_backport", Path(__file__).parents[1] / "scripts/amarel/backport_transformers_import.py"
)
patch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch)


def test_backport_replaces_only_helpers_and_defers_metadata_scan():
    original = """import functools
import importlib.metadata
PACKAGE_DISTRIBUTION_MAPPING = importlib.metadata.packages_distributions()
def _candidate_distribution_names(name):
    return PACKAGE_DISTRIBUTION_MAPPING.get(name, [])
def _is_package_available(name):
    return False
UNRELATED = 42
"""
    upstream = """@functools.cache
def _package_distribution_mapping():
    raise AssertionError("metadata scan must stay deferred")
def _candidate_distribution_names(name):
    return _package_distribution_mapping().get(name, [])
def _is_package_available(name):
    return True
"""
    result = patch.backport(original, upstream)
    namespace = {}
    exec(compile(result, "test-only", "exec"), namespace)
    assert namespace["UNRELATED"] == 42
    assert namespace["_is_package_available"]("test")
    with pytest.raises(AssertionError, match="deferred"):
        namespace["PACKAGE_DISTRIBUTION_MAPPING"].get("flash_attn")
    with pytest.raises(ValueError, match="unpatched"):
        patch.backport(result, upstream)
