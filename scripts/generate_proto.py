"""Regenerate checked-in gRPC bindings from the typed service contract."""

import re
import tomllib
from pathlib import Path

from grpc_tools import protoc
from packaging.requirements import Requirement
from packaging.version import Version

root = Path(__file__).resolve().parents[1]
output = root / "src"
assert (
    protoc.main(
        [
            "grpc_tools.protoc",
            f"-I{root / 'proto'}",
            f"--python_out={output}",
            f"--grpc_python_out={output}",
            "infergrid/proto/control.proto",
        ]
    )
    == 0
)

# A wheel must not permit older runtimes that its checked-in bindings reject.
dependencies = tomllib.loads((root / "pyproject.toml").read_text())["project"]["dependencies"]
minimums = {
    requirement.name: max(Version(s.version) for s in requirement.specifier if s.operator == ">=")
    for requirement in map(Requirement, dependencies)
    if requirement.name in {"grpcio", "protobuf"}
}
for name, filename, pattern in (
    ("grpcio", "control_pb2_grpc.py", r"GRPC_GENERATED_VERSION = '([\d.]+)'"),
    ("protobuf", "control_pb2.py", r"Protobuf Python Version: ([\d.]+)"),
):
    match = re.search(pattern, (output / "infergrid/proto" / filename).read_text())
    assert match is not None
    assert minimums[name] >= Version(match[1]), f"raise {name} minimum to generated {match[1]}"
