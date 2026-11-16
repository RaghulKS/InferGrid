# Allocation-aware accelerator inventory

GPU workers require explicit CUDA_VISIBLE_DEVICES/NVIDIA_VISIBLE_DEVICES and
exactly one CUDA-visible GPU. The CUDA driver maps visible ordinal zero to a UUID;
NVML queries that UUID. Numeric visibility is never interpreted as an NVML physical
index. This handles SLURM remapping without reading another allocation's devices.

Inventory includes CPU count, allocation/cgroup-constrained RAM, GPU model,
capability, driver, total/free/used memory, and available utilization, temperature
and power readings. Unsupported optional counters are omitted. UUIDs are used
privately for ownership fencing and removed from public benchmark reports.

No device reset, firmware management, flashing, privileged counters or hardware
provisioning is performed. MIG needs verified driver/NVML UUID correspondence;
it has not been hardware-validated. CPU workers do not probe NVML at all.
