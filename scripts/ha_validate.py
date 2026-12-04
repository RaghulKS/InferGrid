"""Real, isolated controller kill and fenced synchronous PostgreSQL promotion exercise.

Creates only a unique InferGrid Compose project; always removes that exact project.
Database promotion is operator orchestrated, never inferred from an unreachable node.
"""

import argparse
import json
import os
import secrets
import subprocess
import time
import uuid
from pathlib import Path

import grpc
import httpx

from infergrid.compression import prepare_models
from infergrid.contracts import ModelManifest
from infergrid.proto import control_pb2 as pb
from infergrid.proto import control_pb2_grpc as rpc
from infergrid.runtimes import load_runtime

ROOT = Path(__file__).resolve().parents[1]


def cleanup_volumes(project):
    """Compose down omits volumes replaced by the fresh-replica override."""
    names = subprocess.check_output(
        [
            "docker",
            "volume",
            "ls",
            "--filter",
            f"label=com.docker.compose.project={project}",
            "--format",
            "{{.Name}}",
        ],
        text=True,
    ).splitlines()
    for name in names:
        labels = json.loads(
            subprocess.check_output(
                ["docker", "volume", "inspect", name, "--format", "{{json .Labels}}"],
                text=True,
            )
        )
        if (
            labels.get("com.docker.compose.project") != project
            or labels.get("io.infergrid.owner") != "ha-validation"
        ):
            raise RuntimeError("refusing cleanup of an unowned validation volume")
        subprocess.run(["docker", "volume", "rm", name], check=True, capture_output=True)


class Exercise:
    def __init__(self, output):
        self.project = "infergrid-ha-validation-" + uuid.uuid4().hex[:10]
        self.private = ROOT / ".local" / self.project
        self.private.mkdir(parents=True)
        self.artifacts = self.private / "artifacts"
        prepare_models(self.artifacts, reference_only=True)
        self.token = secrets.token_urlsafe(36)
        self.proxy = self.private / "haproxy.cfg"
        self.proxy.write_text((ROOT / "deploy/ha/haproxy.cfg").read_text())
        self.env_file = self.private / ".env"
        self.env_file.write_text(
            f"INFERGRID_HA_DATABASE_PASSWORD={secrets.token_hex(32)}\n"
            f"INFERGRID_HA_TOKEN={self.token}\n"
            f"INFERGRID_HA_ARTIFACTS={self.artifacts.as_posix()}\n"
            f"INFERGRID_HA_PROXY_CONFIG={self.proxy.as_posix()}\n"
            f"INFERGRID_HA_IMAGE={self.project}:local\n"
        )
        self.files = [ROOT / "deploy/ha/compose.yaml"]
        self.output = Path(output)
        self.report = {
            "scenario": "two controllers; synchronous PostgreSQL pair; fenced manual promotion",
            "controller_failover": "automatic proxy routing",
            "database_failover": "operator orchestrated; old primary stopped before promotion",
            "gpu_validated": False,
            "kubernetes_validated": False,
            "passed": False,
        }
        self.duplicates = 0

    def compose(self, *arguments, timeout=300):
        command = ["docker", "compose", "-p", self.project, "--env-file", str(self.env_file)]
        for file in self.files:
            command.extend(["-f", str(file)])
        live_log = self.private / "compose-live.log"
        with live_log.open("w") as log:
            result = subprocess.run(
                command + list(arguments),
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                env={**os.environ, "COMPOSE_IGNORE_ORPHANS": "true"},
            )
        output = live_log.read_text()
        if result.returncode:
            (self.private / "compose-error.log").write_text(output)
            raise RuntimeError(f"owned Compose operation failed: {arguments[0]}; see private log")
        return output.strip()

    def port(self, service, port):
        return self.compose("port", service, str(port)).rsplit(":", 1)[1]

    def sql(self, service, query):
        return self.compose(
            "exec",
            "-T",
            service,
            "psql",
            "-U",
            "infergrid",
            "-d",
            "infergrid",
            "-Atc",
            query,
            timeout=40,
        )

    def wait(self, predicate, description, timeout=90):
        deadline = time.monotonic() + timeout
        while True:
            try:
                if predicate():
                    return
            except (httpx.HTTPError, grpc.RpcError, RuntimeError):
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(description)
            time.sleep(0.25)

    def stub(self, port):
        connection = grpc.insecure_channel(f"127.0.0.1:{port}")
        return connection, rpc.ControlPlaneStub(connection)

    def invoke(self, method, request):
        return method(request, timeout=10, metadata=(("authorization", f"Bearer {self.token}"),))

    def submit(self, client, request, key):
        result = client.post("/v1/jobs", json=request, headers={"Idempotency-Key": key})
        result.raise_for_status()
        return result.json()

    def start(self, stub, identity):
        lease = self.invoke(stub.Acquire, identity)
        assert lease.available
        owner = pb.LeaseOwner(worker=identity, job_id=lease.job_id, generation=lease.generation)
        self.invoke(stub.Start, owner)
        return lease, owner

    def finish(self, stub, owner, result):
        request = pb.FinishRequest(owner=owner, result_json=json.dumps(result))
        assert self.invoke(stub.Finish, request).accepted
        try:
            self.invoke(stub.Finish, request)
        except grpc.RpcError as error:
            assert error.code() == grpc.StatusCode.FAILED_PRECONDITION
            self.duplicates += 1
        else:
            raise AssertionError("duplicate result accepted")

    def infer(self, lease):
        manifest = ModelManifest.model_validate_json(lease.model_manifest_json)
        runtime = load_runtime(manifest, self.artifacts)
        try:
            return runtime.infer_batch([json.loads(lease.payload_json)])[0]
        finally:
            runtime.close()

    def register(self, stub):
        registration = self.invoke(
            stub.Register,
            pb.RegisterRequest(
                worker_id="ha-validation-worker",
                runtimes=["reference"],
                capacity=1,
                memory_mb=512,
                accelerator="cpu",
                precisions=["fp32"],
            ),
        )
        return pb.WorkerSession(worker_id="ha-validation-worker", session=registration.session)

    def resume_after_database(self, client, stub, identity, lease, owner, jobs):
        # Operator promotion can exceed a lease/session. Recover through fencing and
        # normal scheduling, rather than assuming an old lease remains valid forever.
        try:
            self.finish(stub, owner, self.infer(lease))
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                raise
            self.report["expired_lease_results_rejected"] = 1
        try:
            self.invoke(stub.Heartbeat, pb.HeartbeatRequest(worker=identity))
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                raise
            identity = self.register(stub)
        pending = {
            job["id"]
            for job in jobs
            if client.get(f"/v1/jobs/{job['id']}").json()["state"] != "succeeded"
        }
        until = time.monotonic() + 120
        while pending:
            if time.monotonic() >= until:
                raise TimeoutError("durable jobs did not recover after promotion")
            lease = self.invoke(stub.Acquire, identity)
            if not lease.available:
                time.sleep(0.1)
                continue
            assert lease.job_id in pending
            owner = pb.LeaseOwner(worker=identity, job_id=lease.job_id, generation=lease.generation)
            self.invoke(stub.Start, owner)
            self.finish(stub, owner, self.infer(lease))
            pending.remove(lease.job_id)
        return identity

    def run(self):
        started = time.monotonic()
        try:
            print("Starting isolated synchronous PostgreSQL and two controllers", flush=True)
            self.compose("up", "-d", "--build", timeout=600)
            self.wait(
                lambda: "sync" in self.sql("primary", "SELECT sync_state FROM pg_stat_replication"),
                "synchronous standby did not become ready",
            )
            self.wait(
                lambda: self.sql("standby", "SELECT pg_is_in_recovery()") == "t",
                "standby database did not become readable",
            )
            self.report["postgresql_version"] = self.sql("primary", "SELECT version()")
            base = f"http://127.0.0.1:{self.port('edge', 8080)}"
            with httpx.Client(
                base_url=base,
                timeout=20,
                trust_env=False,
                headers={"Authorization": f"Bearer {self.token}"},
            ) as client:
                self.wait(lambda: client.get("/readyz").status_code == 200, "controllers not ready")
                manifest = ModelManifest.model_validate_json(
                    (self.artifacts / "reference.manifest.json").read_text()
                )
                response = client.post("/v1/models", json=manifest.model_dump())
                response.raise_for_status()
                payload = {"inputs": [[1.0, 2.0, 3.0, 4.0]]}
                request = {
                    "model": manifest.id,
                    "version": manifest.version,
                    "payload": payload,
                    "timeout_s": 600,
                }
                runtime = load_runtime(manifest, self.artifacts)
                try:
                    expected = runtime.infer_batch([payload])[0]
                finally:
                    runtime.close()
                jobs = [
                    self.submit(client, request, "controller-running"),
                    self.submit(client, request, "controller-admitted"),
                ]
                connection, first = self.stub(self.port("control-a", 50051))
                try:
                    identity = self.register(first)
                    lease, owner = self.start(first, identity)
                    assert lease.job_id == jobs[0]["id"]
                    assert client.get(f"/v1/jobs/{lease.job_id}").json()["state"] == "running"
                    print("Killing the controller owning a running RPC lease", flush=True)
                    controller_down = time.monotonic()
                    self.compose("stop", "-t", "0", "control-a")
                finally:
                    connection.close()
                self.wait(
                    lambda: client.get("/readyz").status_code == 200,
                    "surviving controller did not serve traffic",
                )
                connection, survivor = self.stub(self.port("edge", 50051))
                try:
                    self.finish(survivor, owner, self.infer(lease))
                    lease, owner = self.start(survivor, identity)
                    assert lease.job_id == jobs[1]["id"]
                    self.finish(survivor, owner, self.infer(lease))
                    self.report["controller_failover_seconds"] = round(
                        time.monotonic() - controller_down, 3
                    )
                    jobs.extend(
                        [
                            self.submit(client, request, "database-running"),
                            self.submit(client, request, "database-admitted"),
                        ]
                    )
                    lease, owner = self.start(survivor, identity)
                    assert lease.job_id == jobs[2]["id"]
                    self.invoke(survivor.Heartbeat, pb.HeartbeatRequest(worker=identity))
                finally:
                    connection.close()
                print(
                    "Fencing PostgreSQL primary, promoting synchronous standby, rebuilding replica",
                    flush=True,
                )
                database_down = time.monotonic()
                old_id = self.compose("ps", "-q", "primary")
                self.compose("stop", "-t", "0", "primary")
                state = subprocess.check_output(
                    ["docker", "inspect", old_id, "--format", "{{.State.Running}}"],
                    text=True,
                ).strip()
                assert state == "false", "old primary must be stopped before promotion"
                self.report["old_primary_fenced_before_promotion"] = True
                assert self.sql("standby", "SELECT pg_promote(true, 30)") == "t"
                self.sql(
                    "standby",
                    "ALTER SYSTEM SET synchronous_standby_names = 'FIRST 1 (infergrid_primary)'",
                )
                self.sql("standby", "SELECT pg_reload_conf()")
                override = self.private / "rejoin.yaml"
                override.write_text(
                    "services:\n  primary:\n    entrypoint: [bash, /opt/infergrid/standby.sh]\n"
                    "    environment:\n      INFERGRID_UPSTREAM: standby\n"
                    "      PGAPPNAME: infergrid_primary\n"
                    "    volumes:\n      - rejoined-data:/var/lib/postgresql\n"
                    "volumes:\n  rejoined-data:\n    labels: {io.infergrid.owner: ha-validation}\n"
                )
                self.files.append(override)
                self.compose("up", "-d", "--no-deps", "primary")
                self.wait(
                    lambda: (
                        "sync" in self.sql("standby", "SELECT sync_state FROM pg_stat_replication")
                    ),
                    "replacement synchronous replica did not join",
                )
                self.wait(
                    lambda: self.sql("primary", "SELECT pg_is_in_recovery()") == "t",
                    "replacement standby did not become readable",
                )
                assert self.sql("standby", "SELECT pg_is_in_recovery()") == "f"
                self.proxy.write_text(
                    self.proxy.read_text().replace("primary:5432", "standby:5432")
                )
                self.compose("restart", "edge")
                # Docker may assign new ephemeral host ports on container restart.
                client.base_url = f"http://127.0.0.1:{self.port('edge', 8080)}"
                self.wait(
                    lambda: client.get("/readyz").status_code == 200,
                    "promoted database not available",
                )
                connection, survivor = self.stub(self.port("edge", 50051))
                try:
                    identity = self.resume_after_database(
                        client, survivor, identity, lease, owner, jobs[2:4]
                    )
                    jobs.append(self.submit(client, request, "after-database-promotion"))
                    lease, owner = self.start(survivor, identity)
                    assert lease.job_id == jobs[4]["id"]
                    self.finish(survivor, owner, self.infer(lease))
                finally:
                    connection.close()
                self.report["database_failover_and_replica_rebuild_seconds"] = round(
                    time.monotonic() - database_down, 3
                )
                for job in jobs:
                    found = client.get(f"/v1/jobs/{job['id']}")
                    found.raise_for_status()
                    assert found.json()["state"] == "succeeded"
                    assert found.json()["result"] == expected
                    events = client.get(f"/v1/jobs/{job['id']}/events").json()
                    assert sum(event["kind"] == "succeeded" for event in events) == 1
                assert self.submit(client, request, "controller-running")["id"] == jobs[0]["id"]
                self.report.update(
                    passed=True,
                    admitted_jobs=len(jobs),
                    succeeded_jobs=len(jobs),
                    lost_durable_jobs=0,
                    duplicate_accepted_results=0,
                    duplicate_results_rejected=self.duplicates,
                    writable_primaries=1,
                    synchronous_replica_restored=True,
                )
        finally:
            print("Removing only the owned validation Compose project", flush=True)
            try:
                if not self.report["passed"]:
                    try:
                        (self.private / "services.log").write_text(
                            self.compose("logs", "--no-color")
                        )
                    except RuntimeError:
                        pass
                self.compose("down", "--volumes", "--remove-orphans", "--rmi", "local")
                cleanup_volumes(self.project)
                image = self.project + ":local"
                inspected = subprocess.run(
                    [
                        "docker",
                        "image",
                        "inspect",
                        image,
                        "--format",
                        '{{index .Config.Labels "io.infergrid.owner"}}',
                    ],
                    capture_output=True,
                    text=True,
                )
                if inspected.returncode == 0:
                    if inspected.stdout.strip() != "ha-validation":
                        raise RuntimeError("refusing cleanup of an unowned validation image")
                    subprocess.run(
                        ["docker", "image", "rm", image], check=True, capture_output=True
                    )
                self.report["owned_resources_cleaned"] = True
            finally:
                self.env_file.unlink(missing_ok=True)
                self.report["elapsed_seconds"] = round(time.monotonic() - started, 3)
                self.output.parent.mkdir(parents=True, exist_ok=True)
                self.output.write_text(json.dumps(self.report, indent=2) + "\n")
        print(json.dumps(self.report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="benchmarks/results/ha/summary.json")
    Exercise(parser.parse_args().output).run()
