"""Allocation-visible device inventory; never use NVML's account-wide enumeration."""

import os
import platform
import shutil
import tempfile
import uuid

import psutil


def visible_cuda_uuid():
    """Map the single CUDA-visible ordinal through the driver, never guess NVML indices."""
    import ctypes

    driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    count, device = ctypes.c_int(), ctypes.c_int()
    identity = (ctypes.c_ubyte * 16)()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value != 1:
        raise ValueError("GPU worker requires exactly one CUDA-visible allocated device")
    if driver.cuDeviceGet(ctypes.byref(device), 0):
        raise ValueError("cannot resolve CUDA-visible device")
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", driver.cuDeviceGetUuid)
    if get_uuid(ctypes.byref(identity), device):
        raise ValueError("cannot resolve allocation device UUID")
    return "GPU-" + str(uuid.UUID(bytes=bytes(identity)))


def visible_cuda_name():
    """Query the single allocation-visible device when WSL NVML returns bad text."""
    import ctypes

    visible_cuda_uuid()  # Recheck the single-device boundary before using ordinal zero.
    driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    device = ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    if driver.cuDeviceGet(ctypes.byref(device), 0) or driver.cuDeviceGetName(
        name, len(name), device
    ):
        raise ValueError("cannot resolve allocation device name")
    return name.value.decode("utf-8")


def discover(provider="CPUExecutionProvider"):
    info = {
        "os": platform.system(),
        "cpu_count": os.cpu_count(),
        "ram_available_bytes": psutil.virtual_memory().available,
        "gpu_uuids": [],
        "cpu_utilization": psutil.cpu_percent(interval=None) / 100,
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "runtime_disk_free_bytes": shutil.disk_usage(tempfile.gettempdir()).free,
    }
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        try:
            from pathlib import Path

            limit, usage = int(Path(limit_path).read_text()), int(Path(usage_path).read_text())
            info["ram_available_bytes"] = min(info["ram_available_bytes"], max(0, limit - usage))
        except (OSError, ValueError):
            pass
    if os.getenv("SLURM_MEM_PER_NODE", "").isdigit():
        info["ram_available_bytes"] = min(
            info["ram_available_bytes"], int(os.environ["SLURM_MEM_PER_NODE"]) * 2**20
        )
    if provider != "CUDAExecutionProvider":
        return info
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", os.environ.get("NVIDIA_VISIBLE_DEVICES", ""))
    if not visible or visible in {"all", "void", "none", "-1"}:
        raise ValueError("GPU worker requires explicit allocation-visible CUDA_VISIBLE_DEVICES")
    import pynvml as nv

    nv.nvmlInit()
    try:
        devices = []
        for device in [visible_cuda_uuid()]:
            device = device.strip()
            if device.startswith(("GPU-", "MIG-")):
                handle = nv.nvmlDeviceGetHandleByUUID(device)
            else:
                raise ValueError("unsupported allocation device identifier")
            memory = nv.nvmlDeviceGetMemoryInfo(handle)
            identity = nv.nvmlDeviceGetUUID(handle)
            if isinstance(identity, bytes):
                identity = identity.decode()
            try:
                name = nv.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode()
            except UnicodeDecodeError:
                name = visible_cuda_name()
            data = {
                "uuid": identity,
                "model": name,
                "total_bytes": memory.total,
                "free_bytes": memory.free,
                "used_bytes": memory.used,
            }
            try:
                data["utilization"] = nv.nvmlDeviceGetUtilizationRates(handle).gpu / 100
                data["temperature_c"] = nv.nvmlDeviceGetTemperature(handle, 0)
                data["power_w"] = nv.nvmlDeviceGetPowerUsage(handle) / 1000
                data["compute_capability"] = nv.nvmlDeviceGetCudaComputeCapability(handle)
            except nv.NVMLError:
                pass
            devices.append(data)
        if len(devices) != 1:
            raise ValueError("one worker per allocated GPU is required")
        info.update(
            gpus=devices,
            gpu_uuids=[d["uuid"] for d in devices],
            driver=nv.nvmlSystemGetDriverVersion(),
        )
        return info
    finally:
        nv.nvmlShutdown()
