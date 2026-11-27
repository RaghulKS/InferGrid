"""Backport the pinned upstream lazy metadata fix to InferGrid's isolated Transformers 5.22.2."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

UPSTREAM_COMMIT = "fbdb715c41eba47b8e507e3688f55a375be27b0e"
UPSTREAM_URL = (
    "https://raw.githubusercontent.com/huggingface/transformers/"
    + UPSTREAM_COMMIT
    + "/src/transformers/utils/import_utils.py"
)


def backport(original, upstream):
    if "PACKAGE_DISTRIBUTION_MAPPING = importlib.metadata.packages_distributions()" not in original:
        raise ValueError("expected unpatched Transformers 5.22.2 import implementation")
    names = {
        "_package_distribution_mapping",
        "_candidate_distribution_names",
        "_is_package_available",
    }
    lines = upstream.splitlines(keepends=True)
    functions = {}
    for node in ast.parse(upstream).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            first = min([node.lineno, *[item.lineno for item in node.decorator_list]])
            functions[node.name] = "".join(lines[first - 1 : node.end_lineno])
    if functions.keys() != names:
        raise ValueError("pinned upstream helpers missing")
    patched = original.replace(
        "PACKAGE_DISTRIBUTION_MAPPING = importlib.metadata.packages_distributions()",
        functions["_package_distribution_mapping"],
        1,
    )
    compatibility = """
from collections.abc import Mapping as _MetadataMapping
class _LazyDistributionMapping(_MetadataMapping):
    def __getitem__(self, key):
        return _package_distribution_mapping()[key]
    def __iter__(self):
        return iter(_package_distribution_mapping())
    def __len__(self):
        return len(_package_distribution_mapping())
PACKAGE_DISTRIBUTION_MAPPING = _LazyDistributionMapping()
"""
    patched = patched.replace(
        functions["_package_distribution_mapping"],
        functions["_package_distribution_mapping"] + compatibility,
        1,
    )
    for name in ("_candidate_distribution_names", "_is_package_available"):
        node = next(
            node
            for node in ast.parse(patched).body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
        target_lines = patched.splitlines(keepends=True)
        patched = (
            "".join(target_lines[: node.lineno - 1])
            + functions[name]
            + "\n"
            + "".join(target_lines[node.end_lineno :])
        )
    ast.parse(patched)
    return patched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, required=True)
    args = parser.parse_args()
    venv = args.venv.resolve(strict=True)
    if not (venv / "pyvenv.cfg").is_file():
        raise ValueError("target must be an isolated virtual environment")
    packages = list((venv / "lib").glob("python*/site-packages"))
    if len(packages) != 1 or not (packages[0] / "transformers-5.22.2.dist-info").is_dir():
        raise ValueError("backport targets Transformers 5.22.2 only")
    target = packages[0] / "transformers/utils/import_utils.py"
    current = target.read_text()
    backup = target.with_suffix(".py.infergrid-original")
    record = venv / "infergrid-transformers-backport.json"
    if backup.exists():
        previous = json.loads(record.read_text())
        if hashlib.sha256(current.encode()).hexdigest() != previous["patched_sha256"]:
            raise ValueError("target changed outside the recorded InferGrid backport")
        original = backup.read_text()
    else:
        original = current
    with urlopen(UPSTREAM_URL, timeout=30) as response:
        upstream = response.read().decode()
    patched = backport(original, upstream)
    if not backup.exists():
        with backup.open("x") as stream:
            stream.write(original)
    temporary = target.with_suffix(".py.infergrid-tmp")
    temporary.write_text(patched)
    temporary.replace(target)
    report = {
        "package": "transformers",
        "version": "5.22.2",
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_source": UPSTREAM_URL,
        "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "patched_sha256": hashlib.sha256(patched.encode()).hexdigest(),
    }
    (venv / "infergrid-transformers-backport.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
