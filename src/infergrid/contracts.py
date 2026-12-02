"""Validated control-plane contracts shared with runtime and deployment tools."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RuntimeName = Literal["reference", "onnx", "vllm"]
PrecisionName = Literal["fp32", "fp16", "bf16", "int8", "awq", "gptq", "fp8"]


def generation_payload(payload: dict) -> dict:
    if set(payload) - {"prompt", "max_tokens", "temperature", "seed"}:
        raise ValueError("unsupported generation parameter")
    if not isinstance(payload.get("prompt"), str) or not 1 <= len(payload["prompt"]) <= 32000:
        raise ValueError("prompt must contain 1..32000 characters")
    tokens = payload.get("max_tokens", 32)
    temperature = payload.get("temperature", 0)
    seed = payload.get("seed", 0)
    if type(tokens) is not int or not 1 <= tokens <= 2048:
        raise ValueError("max_tokens must be 1..2048")
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be 0..2")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an unsigned 32-bit integer")
    return {**payload, "max_tokens": tokens, "temperature": temperature}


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
    precision: PrecisionName = "fp32"
    input_width: int = Field(default=4, gt=0, le=65536)
    output_width: int = Field(default=3, gt=0, le=65536)
    memory_mb: int = Field(default=0, ge=0)
    accelerator: str = Field(default="cpu", max_length=64)
    license: str = Field(min_length=1, max_length=256)
    provenance: str = Field(min_length=1, max_length=2048)
    numerical_gate: NumericalGate | None = None


class InputArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=512)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size_bytes: int = Field(gt=0, le=4_000_000)


class ModelStateChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: Literal["approved", "deprecated"]


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    version: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    payload: dict[str, Any] = Field(default_factory=dict)
    input_artifact: InputArtifact | None = None
    correlation_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")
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
    runtime_precisions: dict[RuntimeName, list[PrecisionName]] = Field(
        default_factory=dict, max_length=3
    )
    inventory: dict[str, Any] = Field(default_factory=dict)
    loaded_models: list[str] = Field(default_factory=list, max_length=128)

    @field_validator("runtime_precisions")
    @classmethod
    def bounded_capabilities(cls, value):
        if any(not 1 <= len(precisions) <= 8 for precisions in value.values()):
            raise ValueError("each runtime requires 1..8 supported precisions")
        return value
