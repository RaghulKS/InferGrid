"""Real asynchronous gRPC worker-control endpoint."""

import asyncio
import json
import os
import secrets
from pathlib import Path

import grpc
from pydantic import ValidationError

from infergrid.contracts import WorkerInfo
from infergrid.database import StoreUnavailable
from infergrid.proto import control_pb2 as pb
from infergrid.proto import control_pb2_grpc as rpc
from infergrid.security import service_token, validate_bind
from infergrid.store import Conflict


class ControlPlane(rpc.ControlPlaneServicer):
    def __init__(self, store):
        self.store = store

    async def call(self, context, fn, *args, **kwargs):
        token = service_token()
        provided = dict(context.invocation_metadata()).get("authorization", "")
        if token and not secrets.compare_digest(provided, f"Bearer {token}"):
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "authentication required")
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except StoreUnavailable:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "database temporarily unavailable")
        except Conflict as exc:
            if fn.__name__ == "finish":
                from infergrid.metrics import STALE

                STALE.inc()
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except (ValueError, ValidationError, KeyError) as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

    async def Register(self, request, context):
        def register():
            info = WorkerInfo(
                id=request.worker_id,
                runtimes=list(request.runtimes),
                capacity=request.capacity,
                memory_mb=request.memory_mb,
                accelerator=request.accelerator,
                precisions=list(request.precisions),
                runtime_precisions={
                    name: list(support.precisions)
                    for name, support in request.runtime_precisions.items()
                },
                inventory=json.loads(request.inventory_json or "{}"),
            )
            return self.store.register_worker(info)

        session = await self.call(context, register)
        return pb.RegisterResponse(session=session, heartbeat_interval_s=self.store.heartbeat_s / 3)

    async def Heartbeat(self, request, context):
        if len(request.active_leases) > 128:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "too many active leases")
        revoked = await self.call(
            context,
            self.store.heartbeat,
            request.worker.worker_id,
            request.worker.session,
            list(request.loaded_models),
            json.loads(request.telemetry_json or "{}"),
            [(lease.job_id, lease.generation) for lease in request.active_leases],
        )
        return pb.Ack(accepted=True, revoked_job_ids=revoked)

    async def Acquire(self, request, context):
        lease = await self.call(context, self.store.acquire, request.worker_id, request.session)
        if not lease:
            return pb.Lease(available=False)
        return pb.Lease(
            available=True,
            job_id=lease["job_id"],
            generation=lease["generation"],
            worker_id=lease["worker_id"],
            model_manifest_json=json.dumps(lease["model"]),
            payload_json=json.dumps(lease["payload"]),
            deadline_unix=lease["deadline"],
        )

    async def Start(self, request, context):
        await self.call(
            context,
            self.store.start,
            request.worker.worker_id,
            request.worker.session,
            request.job_id,
            request.generation,
        )
        return pb.Ack(accepted=True)

    async def Finish(self, request, context):
        owner = request.owner

        def finish():
            return self.store.finish(
                owner.worker.worker_id,
                owner.worker.session,
                owner.job_id,
                owner.generation,
                result=json.loads(request.result_json) if request.result_json else None,
                error=request.error or None,
                retryable=request.retryable,
            )

        await self.call(context, finish)
        return pb.Ack(accepted=True)

    async def Drain(self, request, context):
        await self.call(context, self.store.drain, request.worker_id, request.session)
        return pb.Ack(accepted=True)


async def start_grpc(store, host="127.0.0.1", port=50051):
    validate_bind(host)
    server = grpc.aio.server(
        options=[
            ("grpc.max_receive_message_length", 2_000_000),
            ("grpc.max_send_message_length", 2_000_000),
        ]
    )
    rpc.add_ControlPlaneServicer_to_server(ControlPlane(store), server)
    cert, key = os.getenv("INFERGRID_TLS_CERT"), os.getenv("INFERGRID_TLS_KEY")
    address = f"{host}:{port}"
    if cert:
        if not key:
            raise ValueError("TLS key required")
        bound = server.add_secure_port(
            address,
            grpc.ssl_server_credentials(((Path(key).read_bytes(), Path(cert).read_bytes()),)),
        )
    else:
        bound = server.add_insecure_port(address)
    if not bound:
        raise RuntimeError("gRPC bind failed")
    await server.start()
    return server, bound
