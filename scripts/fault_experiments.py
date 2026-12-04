"""Actual CPU HTTP/gRPC fault experiments; only exact owned processes are affected."""

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
import httpx
import numpy as np
import psutil

from infergrid.benchmarks import free_port, provenance, wait_until
from infergrid.compression import prepare_models
from infergrid.proto import control_pb2 as pb
from infergrid.proto import control_pb2_grpc as rpc

TERMINAL = {"succeeded", "failed", "expired", "cancelled"}


def prepare(root):
    """A bounded real graph gives the observer time to interrupt actual CPU work."""
    from onnx import TensorProto, helper, numpy_helper

    root.mkdir(parents=True, exist_ok=True)
    prepare_models(root, reference_only=True)
    width, layers = 256, 1024
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["X" if i == 0 else f"v{i - 1}", "W"], [f"v{i}"])
            for i in range(layers)
        ],
        "bounded-real-matmul-chain",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, width])],
        [helper.make_tensor_value_info(f"v{layers - 1}", TensorProto.FLOAT, [None, width])],
        [numpy_helper.from_array(np.eye(width, dtype=np.float32), "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    encoded = model.SerializeToString()
    (root / "matmul.onnx").write_bytes(encoded)
    manifest = {
        "id": "fault-matmul",
        "version": "v1",
        "runtime": "onnx",
        "path": "matmul.onnx",
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "size_bytes": len(encoded),
        "precision": "fp32",
        "input_width": width,
        "output_width": width,
        "memory_mb": 512,
        "accelerator": "cpu",
        "license": "MIT",
        "provenance": f"Generated identity MatMul chain; width={width}, layers={layers}",
    }
    (root / "matmul.manifest.json").write_text(json.dumps(manifest))
    return [json.loads((root / "reference.manifest.json").read_text()), manifest]


class Proxy(rpc.ControlPlaneServicer):
    """Real owned gRPC intermediary; faults never alter machine networking."""

    def __init__(self, target, token):
        self.channel = grpc.insecure_channel(target)
        self.stub = rpc.ControlPlaneStub(self.channel)
        self.metadata = (("authorization", f"Bearer {token}"),)
        self.block_heartbeat = self.block_finish = self.partition = False
        self.calls = []
        self.server = grpc.server(ThreadPoolExecutor(max_workers=16))
        rpc.add_ControlPlaneServicer_to_server(self, self.server)
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()

    def call(self, name, request, context):
        if (
            self.partition
            or (name == "Heartbeat" and self.block_heartbeat)
            or (name == "Finish" and self.block_finish)
        ):
            self.calls.append(
                {"method": name, "at": time.time(), "outcome": "injected_unavailable"}
            )
            context.abort(grpc.StatusCode.UNAVAILABLE, "owned experiment connection blocked")
        try:
            result = getattr(self.stub, name)(request, timeout=4, metadata=self.metadata)
            self.calls.append({"method": name, "at": time.time(), "outcome": "accepted"})
            return result
        except grpc.RpcError as exc:
            self.calls.append({"method": name, "at": time.time(), "outcome": exc.code().name})
            context.abort(exc.code(), exc.details())

    def close(self):
        self.server.stop(0).wait()
        self.channel.close()


for _method in ("Register", "Heartbeat", "Acquire", "Start", "Finish", "Drain"):
    setattr(
        Proxy,
        _method,
        lambda self, request, context, name=_method: self.call(name, request, context),
    )


def job_summary(job, events):
    result = job.get("result")
    return {
        **{k: v for k, v in job.items() if k not in {"result", "request"}},
        "result": result if result is None or len(result.get("outputs", [])) < 8 else None,
        "result_sha256": hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest(),
        "result_shape": list(np.asarray(result["outputs"]).shape) if result else None,
        "events": events,
    }


def measurements(ids, jobs, probes):
    found = {job["id"]: job for job in jobs}
    succeeded = sum(job["state"] == "succeeded" for job in jobs)
    publications = [sum(event["kind"] == "succeeded" for event in j["events"]) for j in jobs]
    return {
        "accepted_ids": sorted(set(ids)),
        "unique_accepted": len(set(ids)),
        "succeeded": succeeded,
        "terminal": sum(j["state"] in TERMINAL for j in jobs),
        "lost_jobs": len(set(ids) - found.keys()),
        "unfinished_jobs": [j["id"] for j in jobs if j["state"] not in TERMINAL],
        "execution_attempts": sum(j["attempts"] for j in jobs),
        "accepted_result_publications": sum(publications),
        "duplicate_valid_publications": sum(max(0, n - 1) for n in publications),
        "extra_lease_attempts": sum(max(0, j["attempts"] - 1) for j in jobs),
        "duplicate_kernel_executions": None,
        "duplicate_kernel_execution_note": "Lease attempts do not prove kernels began/completed.",
        "ready_probe_successes": sum(p["ok"] for p in probes),
        "ready_probe_attempts": len(probes),
        "observed_readiness_availability": sum(p["ok"] for p in probes) / len(probes)
        if probes
        else None,
        "availability_denominator": (
            "successful / attempted independent HTTP readyz probes over the full scenario, "
            "including injection and recovery"
        ),
    }


class Lab:
    def __init__(self, root, artifacts, manifests, queue_limit=100, source_root=None):
        self.root, self.artifacts, self.manifests = root, artifacts, manifests
        root.mkdir(parents=True, exist_ok=True)
        self.port, self.grpc_port = free_port(), free_port()
        self.token = os.urandom(32).hex()
        self.processes, self.logs, self.children, self.ids = [], [], [], []
        self.probes, self.timeline, self.job_observations = [], [], []
        self.db = root / "state.db"
        self.env = dict(
            os.environ,
            INFERGRID_TOKEN=self.token,
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            INFERGRID_ORT_THREADS="1",
        )
        self.env.pop("INFERGRID_DATABASE_URL", None)
        self.env.pop("INFERGRID_TOKEN_FILE", None)
        if source_root:
            self.env["PYTHONPATH"] = str(source_root / "src")
        self.client = httpx.Client(
            base_url=f"http://127.0.0.1:{self.port}",
            timeout=8,
            trust_env=False,
            headers={"Authorization": f"Bearer {self.token}"},
        )
        self.control_args = [
            "serve",
            "--db",
            str(self.db),
            "--artifacts",
            str(artifacts),
            "--port",
            str(self.port),
            "--grpc-port",
            str(self.grpc_port),
            "--heartbeat-s",
            "1.2",
            "--lease-s",
            "1",
            "--queue-limit",
            str(queue_limit),
        ]
        self.stop_observer = threading.Event()
        self.proxy = self.observer = None
        try:
            self.control = self.spawn("control", self.control_args)
            wait_until(lambda: self.client.get("/readyz").is_success, 90)
            for manifest in manifests:
                self.client.post("/v1/models", json=manifest, timeout=120).raise_for_status()
            self.proxy = Proxy(f"127.0.0.1:{self.grpc_port}", self.token)
        except BaseException:
            self.close()
            raise
        self.observer = threading.Thread(target=self.observe, daemon=True)
        self.observer.start()

    def spawn(self, name, args, env=None):
        log = (self.root / f"{name}-{len(self.processes)}.log").open("w")
        self.logs.append(log)
        child_env = dict(self.env, INFERGRID_HEALTH_FILE=str(self.root / f"{name}.ready"))
        if env:
            child_env.update(env)
        process = subprocess.Popen(
            [sys.executable, "-m", "infergrid.cli", *args],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=child_env,
        )
        self.processes.append(process)
        (self.root / "ownership.json").write_text(
            json.dumps(
                {"processes": [{"pid": p.pid, "command": p.args} for p in self.processes]}, indent=2
            )
        )
        self.mark("spawn", role=name, pid=process.pid)
        return process

    def mark(self, event, **details):
        self.timeline.append({"at": time.time(), "event": event, **details})

    def kill(self, process):
        for child in psutil.Process(process.pid).children(recursive=True):
            self.children.append((child.pid, child.create_time()))
        process.kill()
        process.wait(5)

    def worker(self, name, root=None, proxy=False, provider="CPUExecutionProvider"):
        process = self.spawn(
            name,
            [
                "worker",
                "--id",
                name,
                "--target",
                f"127.0.0.1:{self.proxy.port if proxy else self.grpc_port}",
                "--artifacts",
                str(root or self.artifacts),
                "--capacity",
                "1",
                "--batch-size",
                "1",
                "--batch-wait-ms",
                "0",
                "--provider",
                provider,
            ],
        )
        if provider == "CPUExecutionProvider":
            wait_until(
                lambda: any(
                    w["id"] == name and w["state"] == "ready"
                    for w in self.client.get("/v1/workers").json()
                ),
                90,
            )
        return process

    def observe(self):
        completed = set()
        with httpx.Client(
            timeout=0.4, trust_env=False, headers={"Authorization": f"Bearer {self.token}"}
        ) as http:
            while not self.stop_observer.is_set():
                began = time.time()
                try:
                    response = http.get(f"http://127.0.0.1:{self.port}/readyz")
                    ok, code = response.is_success, response.status_code
                except httpx.HTTPError:
                    ok, code = False, None
                self.probes.append({"at": began, "ok": ok, "status": code})
                for job_id in sorted(set(self.ids) - completed):
                    try:
                        response = http.get(f"http://127.0.0.1:{self.port}/v1/jobs/{job_id}")
                        state = response.json().get("state") if response.is_success else None
                        self.job_observations.append(
                            {
                                "at": time.time(),
                                "job_id": job_id,
                                "status": response.status_code,
                                "state": state,
                            }
                        )
                        if state in TERMINAL:
                            completed.add(job_id)
                    except httpx.HTTPError:
                        self.job_observations.append(
                            {"at": time.time(), "job_id": job_id, "status": None, "state": None}
                        )
                self.stop_observer.wait(0.05)

    def submit(self, heavy=False, http_timeout=8, **options):
        manifest = self.manifests[bool(heavy)]
        request = {
            "model": manifest["id"],
            "version": manifest["version"],
            "timeout_s": 60,
            "max_attempts": 3,
            "payload": {"inputs": [[0.01] * 256] * 128}
            if heavy
            else {"inputs": [[5.1, 3.5, 1.4, 0.2]]},
            **options,
        }
        response = self.client.post("/v1/jobs", json=request, timeout=http_timeout)
        if response.is_success:
            self.ids.append(response.json()["id"])
        self.mark(
            "admission",
            status=response.status_code,
            job_id=response.json().get("id"),
            response=response.json() if not response.is_success else None,
        )
        response.raise_for_status()
        return response.json()["id"]

    def job(self, job_id):
        response = self.client.get(f"/v1/jobs/{job_id}")
        response.raise_for_status()
        return response.json()

    def terminal(self, job_id, timeout=60):
        return wait_until(
            lambda: j if (j := self.job(job_id))["state"] in TERMINAL else None, timeout
        )

    def runtime_child(self, worker):
        def find():
            for child in psutil.Process(worker.pid).children(recursive=True):
                if "spawn_main" in " ".join(child.cmdline()):
                    self.children.append((child.pid, child.create_time()))
                    return child

        return wait_until(find, 30)

    def warm(self, worker):
        job_id = self.submit(heavy=True, payload={"inputs": [[0.01] * 256]})
        assert self.terminal(job_id)["state"] == "succeeded"
        return self.runtime_child(worker)

    def active(self, child):
        baseline = sum(child.cpu_times()[:2])
        job_id = self.submit(heavy=True)
        wait_until(
            lambda: (
                self.job(job_id)["state"] == "running"
                and sum(child.cpu_times()[:2]) > baseline + 0.02
            ),
            30,
        )
        self.mark(
            "verified_active_cpu_inference",
            job_id=job_id,
            runtime_pid=child.pid,
            cpu_seconds_delta=sum(child.cpu_times()[:2]) - baseline,
        )
        return job_id

    def close(self):
        self.stop_observer.set()
        if self.observer:
            self.observer.join(2)
        if self.proxy:
            self.proxy.close()
        for process in reversed(self.processes):
            if process.poll() is None:
                for child in psutil.Process(process.pid).children(recursive=True):
                    self.children.append((child.pid, child.create_time()))
                process.terminate()
                try:
                    process.wait(8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(3)
        remaining = []
        for pid, created in set(self.children):
            try:
                child = psutil.Process(pid)
                if child.create_time() == created and child.status() != psutil.STATUS_ZOMBIE:
                    child.kill()
                    remaining.append(pid)
            except psutil.NoSuchProcess:
                pass
        for log in self.logs:
            log.close()
        self.client.close()
        (self.root / "ownership.json").write_text(
            json.dumps({"processes": [], "cleanup": "complete"})
        )
        return {
            "owned_parents_stopped": all(p.poll() is not None for p in self.processes),
            "surviving_children_requiring_exact_pid_cleanup": remaining,
        }


def execute(name, lab):
    """Each fault is applied to a live admitted service, never a fake inference sleep."""
    details = {}
    if name in {
        "worker_death",
        "runtime_failure",
        "execution_timeout",
        "heartbeat_loss",
        "partition_rejoin",
        "control_restart",
        "busy_drain",
        "fleet_loss",
    }:
        worker = lab.worker("victim", proxy=name in {"heartbeat_loss", "partition_rejoin"})
        child = lab.warm(worker)
        if name == "execution_timeout":
            samples, stop = [], threading.Event()

            def sample_cpu():
                while not stop.is_set():
                    try:
                        samples.append({"at": time.time(), "cpu_s": sum(child.cpu_times()[:2])})
                    except psutil.NoSuchProcess:
                        return
                    stop.wait(0.005)

            monitor = threading.Thread(target=sample_cpu, daemon=True)
            monitor.start()
            job_id = lab.submit(heavy=True, timeout_s=1)
            details["outcome"] = lab.terminal(job_id)
            stop.set()
            monitor.join(1)
            details["runtime_cpu_samples"] = samples
            assert details["outcome"]["started"] is not None
            assert len(samples) > 1 and samples[-1]["cpu_s"] > samples[0]["cpu_s"]
            assert details["outcome"]["state"] in {"expired", "failed"}
            assert lab.terminal(lab.submit())["state"] == "succeeded"
            return details
        job_id = lab.active(child)
        injected = time.time()
        lab.mark("fault_injected", scenario=name, job_id=job_id)
        if name == "worker_death":
            lab.kill(worker)
            retry = wait_until(
                lambda: j if (j := lab.job(job_id))["state"] == "retrying" else None, 10
            )
            details["detection_seconds"] = time.time() - injected
            details["retry_generation"] = retry["generation"]
            lab.worker("replacement")
        elif name == "runtime_failure":
            child.kill()
        elif name == "heartbeat_loss":
            lab.proxy.block_heartbeat = True
            lab.proxy.block_finish = True
            wait_until(
                lambda: any(
                    c["method"] == "Heartbeat" and c["outcome"] == "injected_unavailable"
                    for c in lab.proxy.calls
                ),
                5,
            )
            wait_until(
                lambda: lab.job(job_id)["attempts"] > 1 or lab.job(job_id)["state"] == "retrying",
                10,
            )
            details["detection_seconds"] = time.time() - injected
            lab.worker("replacement")
            lab.proxy.block_heartbeat = False
            lab.proxy.block_finish = False
        elif name == "partition_rejoin":
            lab.proxy.partition = True
            wait_until(
                lambda: any(c["outcome"] == "injected_unavailable" for c in lab.proxy.calls), 5
            )
            wait_until(lambda: lab.job(job_id)["state"] == "retrying", 10)
            details["detection_seconds"] = time.time() - injected
            lab.proxy.partition = False
        elif name == "control_restart":
            queued = lab.submit()
            lab.kill(lab.control)
            wait_until(lambda: any(not p["ok"] for p in lab.probes), 5)
            lab.control = lab.spawn("control-restarted", lab.control_args)
            wait_until(lambda: lab.client.get("/readyz").is_success, 30)
            details["queued_result"] = lab.terminal(queued)
        elif name == "busy_drain":
            lab.client.post("/v1/workers/victim/drain").raise_for_status()
            other = lab.submit()
            lab.worker("continuing")
            assert lab.terminal(other)["worker_id"] == "continuing"
        elif name == "fleet_loss":
            second = lab.worker("victim-two")
            queued = [lab.submit(heavy=True) for _ in range(2)] + [lab.submit() for _ in range(3)]
            lab.kill(worker)
            lab.kill(second)
            lab.worker("restored")
            details["restored_jobs"] = [lab.terminal(j)["state"] for j in queued]
        result = lab.terminal(job_id)
        details["recovery_seconds"] = time.time() - injected
        details["outcome"] = result
        assert result["state"] == "succeeded", result
        if name == "busy_drain":
            worker.terminate()
            worker.wait(10)
            details["drained_worker_exit_code"] = worker.returncode
            assert worker.returncode == 0
        if name in {"worker_death", "runtime_failure", "heartbeat_loss", "partition_rejoin"}:
            assert result["attempts"] > 1, result
        assert lab.terminal(lab.submit())["state"] == "succeeded"
    elif name == "corrupt_artifact":
        path = lab.artifacts / "corrupt.npz"
        path.write_bytes(b"actually corrupt artifact")
        manifest = {**lab.manifests[0], "version": "corrupt", "path": path.name}
        response = lab.client.post("/v1/models", json=manifest)
        assert response.status_code in {400, 422}, (response.status_code, response.text)
        assert not any(m["version"] == "corrupt" for m in lab.client.get("/v1/models").json())
        details["rejection"] = response.json()
        details["rejection_status"] = response.status_code
        history = lab.client.get("/v1/model-validations")
        history.raise_for_status()
        rejection = next(
            event
            for event in history.json()
            if event["detail"].get("version") == "corrupt"
            and event["detail"].get("accepted") is False
        )
        assert rejection["detail"]["reason"]
        lab.control.terminate()
        lab.control.wait(10)
        lab.control = lab.spawn("registry-restarted", lab.control_args)
        wait_until(lambda: lab.client.get("/readyz").is_success, 30)
        restored = lab.client.get("/v1/model-validations")
        restored.raise_for_status()
        assert rejection in restored.json()
        details["durable_rejection_after_controller_restart"] = rejection
    elif name == "model_load_failure":
        empty = lab.root / "worker-artifacts"
        empty.mkdir()
        lab.worker("missing-model", root=empty)
        result = lab.terminal(lab.submit())
        assert result["state"] == "failed" and result["attempts"] == 1, result
        details["outcome"] = result
        lab.client.post("/v1/workers/missing-model/drain").raise_for_status()
        lab.worker("healthy")
        assert lab.terminal(lab.submit())["state"] == "succeeded"
    elif name == "duplicate_idempotency":
        lab.worker("healthy")
        request = {
            "model": lab.manifests[0]["id"],
            "version": lab.manifests[0]["version"],
            "payload": {"inputs": [[1.0, 1.0, 1.0, 1.0]]},
        }

        def send(_):
            response = lab.client.post(
                "/v1/jobs", json=request, headers={"Idempotency-Key": "same-real-key"}
            )
            lab.mark("admission", status=response.status_code, job_id=response.json().get("id"))
            return response

        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(send, range(16)))
        assert all(r.is_success for r in responses)
        ids = [r.json()["id"] for r in responses]
        lab.ids.extend(ids)
        assert len(set(ids)) == 1
        bad = lab.client.post(
            "/v1/jobs",
            json={**request, "priority": 1},
            headers={"Idempotency-Key": "same-real-key"},
        )
        assert bad.status_code == 409
        lab.mark("admission", status=bad.status_code, job_id=None)
        assert lab.terminal(ids[0])["state"] == "succeeded"
        details.update(replay_ids=ids, mismatch_status=bad.status_code)
    elif name == "stale_publication":
        channel = grpc.insecure_channel(f"127.0.0.1:{lab.grpc_port}")
        stub = rpc.ControlPlaneStub(channel)
        metadata = (("authorization", f"Bearer {lab.token}"),)
        session = stub.Register(
            pb.RegisterRequest(
                worker_id="held-owner",
                runtimes=["reference"],
                capacity=1,
                memory_mb=512,
                accelerator="cpu",
                precisions=["fp32"],
            ),
            metadata=metadata,
        ).session
        identity = pb.WorkerSession(worker_id="held-owner", session=session)
        job_id = lab.submit()
        lease = stub.Acquire(identity, metadata=metadata)
        owner = pb.LeaseOwner(worker=identity, job_id=lease.job_id, generation=lease.generation)
        stub.Start(owner, metadata=metadata)
        from infergrid.contracts import ModelManifest
        from infergrid.runtimes import load_runtime

        runtime = load_runtime(
            ModelManifest.model_validate_json(lease.model_manifest_json), lab.artifacts
        )
        try:
            actual = runtime.infer_batch([json.loads(lease.payload_json)])[0]
        finally:
            runtime.close()
        lab.mark("old_owner_real_inference_complete_publication_held", job_id=job_id)
        wait_until(lambda: lab.job(job_id)["state"] == "retrying", 10)
        lab.worker("new-owner")
        assert lab.terminal(job_id)["state"] == "succeeded"
        try:
            stub.Finish(
                pb.FinishRequest(owner=owner, result_json=json.dumps(actual)), metadata=metadata
            )
            raise AssertionError("stale publication was accepted")
        except grpc.RpcError as exc:
            assert exc.code() == grpc.StatusCode.FAILED_PRECONDITION
            details["stale_publish_code"] = exc.code().name
        channel.close()
    elif name == "queue_overload":
        accepted, rejected = [], []
        for _ in range(12):
            try:
                accepted.append(lab.submit())
            except httpx.HTTPStatusError as exc:
                rejected.append(exc.response.status_code)
        assert len(accepted) == 4 and rejected == [429] * 8, (accepted, rejected)
        lab.worker("recovery")
        assert all(lab.terminal(j)["state"] == "succeeded" for j in accepted)
        details.update(accepted=accepted, rejected_statuses=rejected)
    elif name == "malformed_request":
        response = lab.client.post("/v1/jobs", json={"model": "bad", "payload": {"inputs": "bad"}})
        assert response.status_code == 422
        lab.mark("admission", status=response.status_code, job_id=None)
        lab.worker("healthy")
        assert lab.terminal(lab.submit())["state"] == "succeeded"
        details["rejection_status"] = response.status_code
    elif name == "store_write_lock":
        injected = time.time()
        with sqlite3.connect(lab.db) as db:
            db.execute("BEGIN IMMEDIATE")
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(lab.submit, http_timeout=20)
                wait_until(pending.done, 15)
                try:
                    pending.result()
                    raise AssertionError("admission bypassed an owned write lock")
                except httpx.HTTPStatusError as exc:
                    assert exc.response.status_code == 503
                    details["unavailable_status"] = exc.response.status_code
                    details["detection_seconds"] = time.time() - injected
                db.rollback()
        lab.worker("healthy")
        assert lab.terminal(lab.submit())["state"] == "succeeded"
        details["recovery_seconds"] = time.time() - injected
        details["fault"] = (
            "owned SQLite write lock exceeded busy timeout; released without corrupting bytes"
        )
    elif name == "unavailable_provider":
        process = lab.worker("cuda-unavailable", provider="CUDAExecutionProvider")
        process.wait(15)
        assert process.returncode != 0
        assert not any(w["id"] == "cuda-unavailable" for w in lab.client.get("/v1/workers").json())
        lab.worker("cpu-healthy")
        assert lab.terminal(lab.submit())["state"] == "succeeded"
        details["exit_code"] = process.returncode
    elif name == "bounded_cpu_memory_pressure":
        # This isolated process limit tests actual allocation failure, never node RAM exhaustion.
        script = """import resource,json
resource.setrlimit(resource.RLIMIT_AS,(64*1024**2,64*1024**2))
try:
    x=bytearray(128*1024**2)
except MemoryError:
    print(json.dumps({'actual_memory_error':True,'address_space_limit_bytes':64*1024**2}))
"""
        response = subprocess.run(
            [sys.executable, "-c", script], check=True, capture_output=True, text=True
        )
        details["bounded_allocation"] = json.loads(response.stdout)
        details["scope"] = (
            "isolated CPU allocation failure; not GPU OOM or inference-runtime memory pressure"
        )
        lab.worker("healthy")
        assert lab.terminal(lab.submit())["state"] == "succeeded"
    else:
        raise ValueError(name)
    return details


SCENARIOS = [
    "worker_death",
    "heartbeat_loss",
    "partition_rejoin",
    "runtime_failure",
    "corrupt_artifact",
    "model_load_failure",
    "execution_timeout",
    "duplicate_idempotency",
    "stale_publication",
    "control_restart",
    "busy_drain",
    "queue_overload",
    "fleet_loss",
    "store_write_lock",
    "malformed_request",
    "bounded_cpu_memory_pressure",
    "unavailable_provider",
]


def retained_results(root):
    results = []
    for name in SCENARIOS:
        path = root / f"{name}.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        # Derive counters from the retained observation arrays, never invent missing samples.
        report["metrics"] = measurements(
            report["metrics"]["accepted_ids"],
            report["jobs"],
            report["independent_readiness_probes"],
        )
        path.write_text(json.dumps(report, indent=2) + "\n")
        results.append(
            {
                "scenario": name,
                "passed": report["passed"],
                "error": report.get("error"),
                "evidence": path.name,
                "service_source_sha256": report["provenance"].get(
                    "executed_service_snapshot_sha256"
                ),
                "run_timestamp": report["provenance"]["timestamp_utc"],
            }
        )
    return results


def external_gpu_fault(root):
    path = root / "benchmarks/results/gpu/worker-oom/gpu-worker-oom.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    if not (
        report.get("passed")
        and report.get("allocation_kernel_cuda")
        and report.get("cuda_oom_observed")
        and report.get("fault_state") == "failed"
        and 1 <= report.get("attempts", 0) <= 10
        and report.get("healthy_next_job_state") == "succeeded"
        and report.get("lost_jobs") == 0
    ):
        return None
    return {
        "evidence": str(path.relative_to(root)).replace("\\", "/"),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "scope": "separate allocated GPU worker OOM, bounded retries and healthy next inference",
        "attempts": report["attempts"],
        "source_archive_sha256": report.get("source_archive_sha256"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/faults"))
    parser.add_argument("--scenario", choices=SCENARIOS, action="append")
    parser.add_argument(
        "--runtime-root",
        type=Path,
        help="Owned local scratch path for DBs/artifacts; use Linux storage under WSL",
    )
    args = parser.parse_args()
    root = args.output.resolve()
    runtime = args.runtime_root.resolve() if args.runtime_root else root / ".runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    manifests = prepare(runtime / "artifacts")
    reports = []
    source = provenance()
    snapshot = runtime / f"source-{time.time_ns()}"
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "src",
        snapshot / "src",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copyfile(__file__, snapshot / "fault_experiments.py")
    frozen_files = {
        str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(snapshot.rglob("*"))
        if p.is_file()
    }
    source["executed_service_snapshot_sha256"] = hashlib.sha256(
        json.dumps(frozen_files, sort_keys=True).encode()
    ).hexdigest()
    source["executed_service_snapshot_files"] = frozen_files
    for name in args.scenario or SCENARIOS:
        lab = Lab(
            runtime / f"{name}-{time.time_ns()}",
            runtime / "artifacts",
            manifests,
            queue_limit=4 if name == "queue_overload" else 100,
            source_root=snapshot,
        )
        report = {
            "scenario": name,
            "passed": False,
            "provenance": source,
            "physical_gpus": 0,
            "worker_provider": "CPUExecutionProvider",
            "manifests": manifests,
            "configuration": {
                "heartbeat_s": 1.2,
                "lease_s": 1,
                "capacity": 1,
                "batch_size": 1,
                "batch_wait_ms": 0,
                "ort_threads": 1,
            },
        }
        try:
            report["details"] = execute(name, lab)
            report["passed"] = True
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            lab.stop_observer.set()
            lab.observer.join(2)
            jobs = []
            for job_id in sorted(set(lab.ids)):
                try:
                    job = lab.job(job_id)
                    events = lab.client.get(f"/v1/jobs/{job_id}/events").json()
                    if job["state"] == "succeeded":
                        expected = (
                            np.full((128, 256), 0.01, dtype=np.float32)
                            if job["request"]["model"] == "fault-matmul"
                            and len(job["request"]["payload"]["inputs"]) == 128
                            else None
                        )
                        if expected is not None:
                            assert np.allclose(
                                job["result"]["outputs"], expected, atol=1e-6, rtol=0
                            )
                    jobs.append(job_summary(job, events))
                except Exception as exc:
                    report.setdefault("collection_errors", []).append(
                        f"{job_id}: {type(exc).__name__}: {exc}"
                    )
            report.update(
                jobs=jobs,
                metrics=measurements(lab.ids, jobs, lab.probes),
                timeline=lab.timeline,
                independent_readiness_probes=lab.probes,
                independent_job_observations=lab.job_observations,
                proxy_calls=lab.proxy.calls,
                admission_response_counts=dict(
                    Counter(
                        str(event["status"])
                        for event in lab.timeline
                        if event["event"] == "admission"
                    )
                ),
            )
            report["cleanup"] = lab.close()
            if (
                report.get("collection_errors")
                or report["metrics"]["lost_jobs"]
                or (
                    report["metrics"]["unfinished_jobs"]
                    or report["metrics"]["duplicate_valid_publications"]
                )
            ):
                report["passed"] = False
            (root / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
            reports.append(
                {"scenario": name, "passed": report["passed"], "error": report.get("error")}
            )
            print(json.dumps(reports[-1]), flush=True)
    gpu_fault = external_gpu_fault(Path(__file__).resolve().parents[1])
    summary = {
        "provenance": source,
        "results": retained_results(root),
        "executed_this_invocation": reports,
        "source_after": provenance(),
        "open_hardware_scenarios": ["GPU worker pod deletion"]
        + ([] if gpu_fault else ["GPU memory pressure"]),
        "external_gpu_fault": gpu_fault,
        "cpu_pod_evidence": "benchmarks/results/kubernetes/active-recovery.json",
        "limitations": [
            "Short CPU experiments; readiness sample ratio is not production availability.",
            "Extra lease attempts are not a count of duplicate GPU/CPU kernel executions.",
            "CPU allocation-pressure test does not substitute for a real runtime/GPU OOM.",
        ],
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not all(r["passed"] for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
