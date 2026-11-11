"""Regenerate checked-in gRPC bindings from the typed service contract."""

from pathlib import Path

from grpc_tools import protoc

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
