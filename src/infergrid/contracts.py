"""Validated control-plane contracts shared with runtime and deployment tools."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RuntimeName = Literal["reference", "onnx", "vllm"]


class NumericalGate(BaseModel):
    """Operator-configured golden outputs; integrity checks alone do not prove quality."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    inputs: list[list[float]] = Field(min_length=1, max_length=256)
    expected: list[list[float]] = Field(min_length=1, max_length=256)
    max_abs_error: float = Field(ge=0, le=1)


class ModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    version: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    runtime: RuntimeName
    path: str = Field(min_length=1, max_length=512)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size_bytes: int = Field(gt=0, le=10_000_000_000)
    precision: Literal["fp32", "fp16", "bf16", "int8", "awq", "gptq", "fp8"] = "fp32"
    input_width: int = Field(default=4, gt=0, le=65536)
    output_width: int = Field(default=3, gt=0, le=65536)
    memory_mb: int = Field(default=0, ge=0)
    accelerator: str = Field(default="cpu", max_length=64)
    license: str = Field(min_length=1, max_length=256)
    provenance: str = Field(min_length=1, max_length=2048)
    numerical_gate: NumericalGate | None = None


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    version: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    payload: dict[str, Any]
    priority: int = Field(default=0, ge=0, le=100)
    timeout_s: float = Field(default=60, gt=0, le=86400)
    max_attempts: int = Field(default=3, ge=1, le=10)
    memory_mb: int = Field(default=0, ge=0, le=1_000_000)
    accelerator: str = Field(default="cpu", max_length=64)
    precision: str = Field(default="fp32", max_length=16)

    @field_validator("payload")
    @classmethod
    def bounded_payload(cls, value: dict[str, Any]) -> dict[str, Any]:
        import json

        if len(json.dumps(value, allow_nan=False)) > 512_000:
            raise ValueError("payload exceeds 512 KB")
        return value


class WorkerInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,96}$")
    runtimes: list[RuntimeName] = Field(min_length=1, max_length=3)
    capacity: int = Field(default=8, ge=1, le=128)
    memory_mb: int = Field(default=0, ge=0, le=10_000_000)
    accelerator: str = Field(default="cpu", max_length=64)
    precisions: list[str] = Field(default_factory=lambda: ["fp32"], max_length=8)
    inventory: dict[str, Any] = Field(default_factory=dict)
    loaded_models: list[str] = Field(default_factory=list, max_length=128)
