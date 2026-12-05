"""Independent pull worker with heartbeats, bounded concurrency and supervised runtimes."""

import asyncio
import importlib.util
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import grpc
import httpx
from prometheus_client import start_http_server

from infergrid.batching import DynamicBatcher
from infergrid.contracts import ModelManifest
from infergrid.inventory import discover
from infergrid.metrics import LOAD_FAILURES, LOADED, MODEL_LOAD, worker_resources
from infergrid.proto import control_pb2 as pb
from infergrid.proto import control_pb2_grpc as rpc
from infergrid.runtime_process import RuntimeProcess
from infergrid.security import channel, metadata

LOG = logging.getLogger("infergrid.worker")


def health_path():
    return Path(
        os.getenv(
            "INFERGRID_HEALTH_FILE", str(Path(tempfile.gettempdir()) / "infergrid-worker-ready")
        )
    )


class Worker:
    def __init__(
        self,
        target,
        root,
        worker_id,
        *,
        capacity=8,
        batch_size=8,
        batch_wait_ms=5,
        provider="CPUExecutionProvider",
    ):
        if not 1 <= batch_size <= capacity <= 128 or not 0 <= batch_wait_ms <= 1000:
            raise ValueError("require 1 <= batch-size <= capacity <= 128 and wait 0..1000 ms")
        self.target, self.root, self.id = target, str(Path(root).resolve()), worker_id
        self.capacity, self.batch_size, self.batch_wait_ms = capacity, batch_size, batch_wait_ms
        self.provider = provider
        self.stop = asyncio.Event()
        self.tasks = set()
        self.leases = {}
        self.runtime_lock = asyncio.Condition()
        self.model_key = None
        self.runtime = None
        self.batcher = None
        self.users = 0
        self.stale = False

    async def close_runtime(self):
        if self.batcher:
            await self.batcher.close()
        elif self.runtime:
            await asyncio.to_thread(self.runtime.close)
        self.runtime = self.batcher = self.model_key = None
        LOADED.set(0)

    async def enter_runtime(self, manifest, deadline):
        key = f"{manifest.id}:{manifest.version}"
        async with self.runtime_lock:
            await asyncio.wait_for(
                self.runtime_lock.wait_for(lambda: self.users == 0 or self.model_key == key),
                max(0, deadline - time.time()),
            )
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError("job deadline expired before model loading")
            if self.model_key != key or self.runtime is None:
                await self.close_runtime()
                load_started = time.monotonic()
                try:
                    factory: Callable[..., Any]
                    arguments: tuple[Any, ...]
                    if manifest.runtime == "vllm":
                        from infergrid.runtimes import load_runtime

                        factory = load_runtime
                        arguments = (manifest, self.root, self.provider)
                    else:
                        factory = RuntimeProcess
                        arguments = (manifest, self.root, self.provider, min(30, remaining))
                    loading = asyncio.create_task(asyncio.to_thread(factory, *arguments))
                    try:
                        self.runtime = await asyncio.shield(loading)
                    except asyncio.CancelledError:
                        # Close resources returned by a cancelled constructor thread.
                        while not loading.done():
                            with suppress(asyncio.CancelledError, Exception):
                                await asyncio.shield(loading)
                        with suppress(Exception):
                            abandoned = loading.result()
                            closing = asyncio.create_task(asyncio.to_thread(abandoned.close))
                            while not closing.done():
                                with suppress(asyncio.CancelledError):
                                    await asyncio.shield(closing)
                            closing.result()
                        raise
                    if manifest.runtime != "vllm":
                        self.batcher = DynamicBatcher(
                            self.runtime, self.batch_size, self.batch_wait_ms, self.capacity
                        )
                    self.model_key = key
                    LOADED.set(1)
                    MODEL_LOAD.labels("succeeded").observe(time.monotonic() - load_started)
                except Exception:
                    LOAD_FAILURES.inc()
                    MODEL_LOAD.labels("failed").observe(time.monotonic() - load_started)
                    raise
            self.users += 1
            return self.runtime, self.batcher

    async def execute(self, lease, identity):
        owner = pb.LeaseOwner(worker=identity, job_id=lease.job_id, generation=lease.generation)
        entered = False
        try:
            await self.stub.Start(owner, timeout=3, metadata=metadata())
            manifest = ModelManifest.model_validate_json(lease.model_manifest_json)
            remaining = lease.deadline_unix - time.time()
            if remaining <= 0:
                raise TimeoutError("job deadline expired")
            runtime, batcher = await self.enter_runtime(manifest, lease.deadline_unix)
            entered = True
            remaining = lease.deadline_unix - time.time()
            payload = json.loads(lease.payload_json)
            if set(payload) == {"input_artifact"}:
                from infergrid.artifacts import input_payload
                from infergrid.contracts import InputArtifact

                payload = await asyncio.to_thread(
                    input_payload,
                    InputArtifact.model_validate(payload["input_artifact"]),
                    self.root,
                    manifest.input_width,
                )
            if remaining <= 0:
                raise TimeoutError("job deadline expired during model loading")
            if batcher:
                result = await batcher.submit(payload, time.monotonic() + remaining)
            else:
                # vLLM receives concurrent independent requests; it owns token-level batching.
                result = await runtime.ainfer(payload, timeout_s=max(0.001, remaining))
            request = pb.FinishRequest(owner=owner, result_json=json.dumps(result, allow_nan=False))
        except asyncio.CancelledError:
            raise
        except grpc.aio.AioRpcError as exc:
            LOG.warning("lease RPC failed: %s", exc.code().name)
            return
        except Exception as exc:
            LOG.warning("job %s failed: %s", lease.job_id, exc)
            fatal_device = any(
                message in str(exc).lower()
                for message in (
                    "uncorrectable ecc",
                    "device has been lost",
                    "gpu is lost",
                )
            )
            if fatal_device:
                self.stop.set()
            permanent_http = (
                isinstance(exc, httpx.HTTPStatusError)
                and 400 <= exc.response.status_code < 500
                and exc.response.status_code not in (408, 429)
            )
            request = pb.FinishRequest(
                owner=owner,
                error=f"{type(exc).__name__}: {exc}"[:2048],
                retryable=fatal_device
                or (not isinstance(exc, (ValueError, TimeoutError)) and not permanent_http),
            )
        finally:
            if entered:
                async with self.runtime_lock:
                    self.users -= 1
                    if self.users == 0:
                        if self.runtime and getattr(self.runtime, "closed", False):
                            await self.close_runtime()
                        self.runtime_lock.notify_all()
        for attempt in range(3):
            try:
                await self.stub.Finish(request, timeout=3, metadata=metadata())
                return
            except grpc.aio.AioRpcError as exc:
                if exc.code() not in (
                    grpc.StatusCode.UNAVAILABLE,
                    grpc.StatusCode.DEADLINE_EXCEEDED,
                ):
                    return
                await asyncio.sleep(0.2 * 2**attempt)

    async def heartbeat(self, identity, interval):
        while True:
            try:
                inventory = await asyncio.to_thread(discover, self.provider)
                inventory["artifact_readable"] = os.access(self.root, os.R_OK)
                worker_resources(inventory)
                response = await self.stub.Heartbeat(
                    pb.HeartbeatRequest(
                        worker=identity,
                        loaded_models=[self.model_key] if self.model_key else [],
                        telemetry_json=json.dumps(inventory),
                        active_leases=[
                            pb.LeaseOwner(job_id=lease[0], generation=lease[1])
                            for lease in self.leases.values()
                        ],
                    ),
                    timeout=3,
                    metadata=metadata(),
                )
                for task, lease in tuple(self.leases.items()):
                    if lease[0] in response.revoked_job_ids:
                        task.cancel()
                path = health_path()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(str(time.time()))
            except grpc.aio.AioRpcError as exc:
                health_path().unlink(missing_ok=True)
                if exc.code() == grpc.StatusCode.FAILED_PRECONDITION:
                    self.stale = True
                    return
            except Exception:
                LOG.exception("worker health failed")
                self.stale = True
                return
            await asyncio.sleep(interval)

    async def run(self):
        inventory = await asyncio.to_thread(discover, self.provider)
        runtimes = [] if inventory.get("gpus") else ["reference"]
        if importlib.util.find_spec("onnxruntime"):
            import onnxruntime as ort

            if self.provider in ort.get_available_providers():
                runtimes.append("onnx")
        if os.getenv("INFERGRID_VLLM_URL"):
            runtimes.append("vllm")
        precisions = ["fp32", "int8", "fp16"] if "onnx" in runtimes else ["fp32"]
        runtime_precisions = {"reference": ["fp32"]} if "reference" in runtimes else {}
        if "onnx" in runtimes:
            runtime_precisions["onnx"] = ["fp32", "int8", "fp16"]
        if "vllm" in runtimes:
            configured = os.getenv("INFERGRID_VLLM_PRECISIONS", "fp16").split(",")
            if not configured or any(
                p not in {"fp16", "bf16", "gptq", "awq", "fp8"} for p in configured
            ):
                raise ValueError("invalid operator-configured vLLM precisions")
            precisions = sorted(set(precisions + configured))
            runtime_precisions["vllm"] = configured
        gpu = inventory.get("gpus", [])
        memory_mb = int(
            (gpu[0]["free_bytes"] if gpu else inventory["ram_available_bytes"]) * 0.8 / 2**20
        )
        LOG.info("worker %s connecting", self.id)
        async with channel(self.target) as connection:
            # DNS/HTTP2 startup has a separate budget from the registration transaction.
            await asyncio.wait_for(connection.channel_ready(), timeout=15)
            if self.stop.is_set():
                return
            self.stub = rpc.ControlPlaneStub(connection)
            response = await self.stub.Register(
                pb.RegisterRequest(
                    worker_id=self.id,
                    runtimes=runtimes,
                    capacity=self.capacity,
                    memory_mb=memory_mb,
                    accelerator="cuda" if gpu else "cpu",
                    precisions=precisions,
                    runtime_precisions={
                        name: pb.RuntimePrecision(precisions=values)
                        for name, values in runtime_precisions.items()
                    },
                    inventory_json=json.dumps(inventory),
                ),
                timeout=5,
                metadata=metadata(),
            )
            identity = pb.WorkerSession(worker_id=self.id, session=response.session)
            heartbeat = asyncio.create_task(self.heartbeat(identity, response.heartbeat_interval_s))
            try:
                while not self.stop.is_set() and not self.stale:
                    self.tasks = {t for t in self.tasks if not t.done()}
                    self.leases = {t: lease for t, lease in self.leases.items() if not t.done()}
                    if len(self.tasks) >= self.capacity:
                        await asyncio.wait(
                            self.tasks, timeout=0.1, return_when=asyncio.FIRST_COMPLETED
                        )
                        continue
                    lease = await self.stub.Acquire(identity, timeout=3, metadata=metadata())
                    if lease.available:
                        task = asyncio.create_task(self.execute(lease, identity))
                        self.tasks.add(task)
                        self.leases[task] = (lease.job_id, lease.generation)
                    else:
                        await asyncio.sleep(0.05)
                with suppress(grpc.aio.AioRpcError):
                    await self.stub.Drain(identity, timeout=3, metadata=metadata())
                if self.tasks and not self.stale:
                    _, pending = await asyncio.wait(self.tasks, timeout=30)
                    for task in pending:
                        task.cancel()
            finally:
                self.stop.set()
                for task in self.tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*self.tasks, return_exceptions=True)
                heartbeat.cancel()
                with suppress(asyncio.CancelledError):
                    await heartbeat
                if self.runtime and hasattr(self.runtime, "abort"):
                    self.runtime.abort()
                await self.close_runtime()
                health_path().unlink(missing_ok=True)


async def run_worker(*args, **kwargs):
    shutdown = asyncio.Event()
    while not shutdown.is_set():
        worker = Worker(*args, **kwargs)
        loop = asyncio.get_running_loop()
        import signal

        def request_shutdown(worker=worker):
            shutdown.set()
            worker.stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            with suppress(NotImplementedError):
                loop.add_signal_handler(sig, request_shutdown)
        try:
            await worker.run()
            if not worker.stale:
                return
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.UNAUTHENTICATED:
                raise
            LOG.warning("control plane unavailable: %s", exc.code().name)
        except TimeoutError:
            LOG.warning("control plane connection timed out")
        try:
            await asyncio.wait_for(shutdown.wait(), timeout=1)
        except TimeoutError:
            pass


def expose_metrics(host, port):
    if port:
        from infergrid.security import loopback

        if not loopback(host) and os.getenv("INFERGRID_ALLOW_INSECURE") != "1":
            raise ValueError("network worker exporter requires explicit private-network mode")
        start_http_server(port, addr=host)
