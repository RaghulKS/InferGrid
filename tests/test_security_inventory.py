"""Regression checks for fail-closed credentials and allocation-correct GPU identity."""

import ctypes
import sys
import uuid
from types import SimpleNamespace

import pytest

from infergrid import inventory, security


def test_configured_empty_token_file_fails_closed(tmp_path, monkeypatch):
    token_file = tmp_path / "token"
    token_file.write_text(" \n")
    monkeypatch.delenv("INFERGRID_TOKEN", raising=False)
    monkeypatch.setenv("INFERGRID_TOKEN_FILE", str(token_file))
    with pytest.raises(ValueError):
        security.service_token()


def test_unconfigured_loopback_auth_remains_supported(monkeypatch):
    monkeypatch.delenv("INFERGRID_TOKEN", raising=False)
    monkeypatch.delenv("INFERGRID_TOKEN_FILE", raising=False)
    assert security.service_token() == ""
    security.validate_bind("127.0.0.1")


def test_token_file_rotation_preserves_explicit_auth(tmp_path, monkeypatch):
    token_file = tmp_path / "token"
    token_file.write_text("a" * 40)
    monkeypatch.delenv("INFERGRID_TOKEN", raising=False)
    monkeypatch.setenv("INFERGRID_TOKEN_FILE", str(token_file))
    assert security.service_token() == "a" * 40
    token_file.write_text("")
    with pytest.raises(ValueError):
        security.service_token()


@pytest.mark.parametrize("invalid_nvml_name", [False, True])
def test_remapped_cuda_ordinal_uses_driver_uuid_not_nvml_index(monkeypatch, invalid_nvml_name):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(inventory, "visible_cuda_uuid", lambda: "GPU-allocated-physical-one")
    monkeypatch.setattr(inventory, "visible_cuda_name", lambda: "Test allocated GPU")
    calls = []

    def by_uuid(value):
        calls.append(value)
        assert value == "GPU-allocated-physical-one"
        return "allocated-handle"

    def by_index(value):
        pytest.fail("CUDA visible ordinal must never be treated as a physical NVML index")

    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=by_uuid,
        nvmlDeviceGetHandleByIndex=by_index,
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(total=1024, free=800, used=224),
        nvmlDeviceGetUUID=lambda h: "GPU-allocated-physical-one",
        nvmlDeviceGetName=lambda h: b"\xff" if invalid_nvml_name else "Test allocated GPU",
        nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=20),
        nvmlDeviceGetTemperature=lambda h, sensor: 40,
        nvmlDeviceGetPowerUsage=lambda h: 50000,
        nvmlDeviceGetCudaComputeCapability=lambda h: (8, 0),
        nvmlSystemGetDriverVersion=lambda: "test-driver",
        NVMLError=RuntimeError,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    result = inventory.discover("CUDAExecutionProvider")
    assert result["gpu_uuids"] == ["GPU-allocated-physical-one"]
    assert result["gpus"][0]["free_bytes"] == 800
    assert result["gpus"][0]["model"] == "Test allocated GPU"
    assert calls == ["GPU-allocated-physical-one"]


def test_visible_cuda_uuid_uses_only_single_visible_ordinal(monkeypatch):
    expected = uuid.UUID("12345678-1234-5678-9abc-123456789abc")
    ordinals = []

    def count(pointer):
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int)).contents.value = 1
        return 0

    def device(pointer, ordinal):
        ordinals.append(ordinal)
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int)).contents.value = 7
        return 0

    def identity(pointer, device):
        assert device.value == 7
        ctypes.memmove(pointer, expected.bytes, 16)
        return 0

    driver = SimpleNamespace(
        cuInit=lambda flags: 0,
        cuDeviceGetCount=count,
        cuDeviceGet=device,
        cuDeviceGetUuid=identity,
        cuDeviceGetUuid_v2=identity,
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda library: driver)
    assert inventory.visible_cuda_uuid() == f"GPU-{expected}"
    assert ordinals == [0]


def test_multiple_visible_cuda_devices_require_separate_workers(monkeypatch):
    def count(pointer):
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int)).contents.value = 2
        return 0

    driver = SimpleNamespace(cuInit=lambda flags: 0, cuDeviceGetCount=count)
    monkeypatch.setattr(ctypes, "CDLL", lambda library: driver)
    with pytest.raises(ValueError, match="exactly one"):
        inventory.visible_cuda_uuid()
