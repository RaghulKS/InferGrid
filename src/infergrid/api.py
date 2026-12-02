"""Authenticated admission API, results, registry and service lifecycle."""

import asyncio
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from infergrid.artifacts import input_payload, validate_manifest
from infergrid.contracts import JobRequest, ModelManifest, ModelStateChange
from infergrid.database import StoreUnavailable
from infergrid.metrics import HTTP_LATENCY, REQUESTS, VALIDATIONS, EventMetrics
from infergrid.security import service_token
from infergrid.store import Conflict, Overloaded, Store
from infergrid.transport import start_grpc

LOG = logging.getLogger(__name__)


def create_app(
    store: Store,
    artifacts: str | Path,
    *,
    grpc_host="127.0.0.1",
    grpc_port=50051,
    grpc_enabled=True,
):
    root = Path(artifacts).resolve()
    root.mkdir(parents=True, exist_ok=True)
    metrics = EventMetrics()

    @asynccontextmanager
    async def lifespan(app):
        server = None
        if grpc_enabled:
            server, _ = await start_grpc(store, grpc_host, grpc_port)

        async def recover():
            while True:
                try:
                    await asyncio.to_thread(store.recover)
                    await asyncio.to_thread(metrics.update, store)
                except StoreUnavailable:
                    LOG.warning("database unavailable; recovery will reconnect")
                await asyncio.sleep(0.5)

        task = asyncio.create_task(recover())
        app.state.recovery = task
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            if server:
                await server.stop(3)

    app = FastAPI(title="InferGrid", version="0.1.0rc1", lifespan=lifespan)

    @app.middleware("http")
    async def request_timing(request: Request, call_next):
        path = request.url.path
        operation = (
            "infer"
            if path == "/v1/infer"
            else "submit"
            if path == "/v1/jobs" and request.method == "POST"
            else "registry"
            if path.startswith(("/v1/models", "/v1/model-"))
            else "read"
        )
        began, status = time.monotonic(), "5xx"
        try:
            response = await call_next(request)
            status = f"{response.status_code // 100}xx"
            return response
        finally:
            HTTP_LATENCY.labels(operation, status).observe(time.monotonic() - began)

    @app.middleware("http")
    async def body_limit(request: Request, call_next):
        limit = 600_000
        try:
            length = int(request.headers.get("content-length", 0))
        except ValueError:
            return JSONResponse({"detail": "invalid content length"}, status_code=400)
        if length < 0 or length > limit:
            return JSONResponse({"detail": "request too large"}, status_code=413)
        if request.method in {"POST", "PUT", "PATCH"}:
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > limit:
                    return JSONResponse({"detail": "request too large"}, status_code=413)
            request._body = bytes(body)
        return await call_next(request)

    def authenticate(authorization: str | None = Header(default=None)):
        token = service_token()
        if token and not secrets.compare_digest(authorization or "", f"Bearer {token}"):
            raise HTTPException(401, "authentication required")

    @app.exception_handler(Conflict)
    async def conflict(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(StoreUnavailable)
    async def unavailable(request, exc):
        return JSONResponse(
            {"detail": "database temporarily unavailable"},
            status_code=503,
            headers={"Retry-After": "1"},
        )

    @app.exception_handler(Overloaded)
    async def overloaded(request, exc):
        REQUESTS.labels("rejected").inc()
        return JSONResponse({"detail": str(exc)}, status_code=429, headers={"Retry-After": "1"})

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    @app.get("/readyz")
    def ready():
        if hasattr(app.state, "recovery") and app.state.recovery.done():
            raise HTTPException(503, "recovery controller stopped")
        store.counts()
        if not os.access(root, os.R_OK):
            raise HTTPException(503, "artifact storage unreadable")
        return {"status": "ready"}

    secured = [Depends(authenticate)]

    @app.get("/metrics", dependencies=secured)
    def metrics_endpoint():
        metrics.update(store)
        return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.post("/v1/models", dependencies=secured, status_code=201)
    def register_model(manifest: ModelManifest):
        try:
            validate_manifest(manifest, root)
        except Exception as exc:
            VALIDATIONS.labels("rejected").inc()
            store.reject_model(manifest, str(exc).replace(str(root), "<artifact-root>"))
            raise ValueError(f"artifact rejected: {exc}") from exc
        result = store.register_model(manifest)
        VALIDATIONS.labels("approved").inc()
        return result

    @app.get("/v1/models", dependencies=secured)
    def models():
        return store.models()

    @app.get("/v1/model-registry", dependencies=secured)
    def model_registry():
        return store.model_registry()

    @app.get("/v1/model-validations", dependencies=secured)
    def model_validations():
        return [event for event in store.events() if event["kind"] == "model_validated"]

    @app.post("/v1/models/{name}/{version}/state", dependencies=secured)
    def model_state(name: str, version: str, change: ModelStateChange):
        if change.state == "approved":
            manifest = next(
                (m for m in store.models() if m["id"] == name and m["version"] == version), None
            )
            if manifest is None:
                raise KeyError("model not found")
            register_model(ModelManifest.model_validate(manifest))
        return store.set_model_state(name, version, change.state)

    def validate_input(request):
        if request.input_artifact is not None:
            manifest = next(
                (
                    m
                    for m in store.models()
                    if m["id"] == request.model and m["version"] == request.version
                ),
                None,
            )
            if manifest is None:
                raise ValueError("unknown approved model version")
            model = ModelManifest.model_validate(manifest)
            if model.runtime == "vllm" or request.payload:
                raise ValueError("choose tensor input artifact or inline inputs")
            input_payload(request.input_artifact, root, model.input_width)

    @app.post("/v1/jobs", dependencies=secured, status_code=202)
    def submit(request: JobRequest, idempotency_key: str | None = Header(default=None)):
        validate_input(request)
        job = store.submit(request, idempotency_key)
        REQUESTS.labels("accepted").inc()
        return job

    @app.get("/v1/jobs/{job_id}", dependencies=secured)
    def get_job(job_id: str):
        return store.get(job_id)

    @app.post("/v1/jobs/{job_id}/cancel", dependencies=secured)
    def cancel(job_id: str):
        return store.cancel(job_id)

    @app.get("/v1/jobs/{job_id}/events", dependencies=secured)
    def events(job_id: str):
        store.get(job_id)
        return store.events(job_id)

    @app.get("/v1/workers", dependencies=secured)
    def workers():
        return store.workers()

    @app.post("/v1/workers/{worker_id}/drain", dependencies=secured)
    def drain(worker_id: str):
        store.drain(worker_id)
        return {"draining": True}

    @app.post("/v1/infer", dependencies=secured)
    async def infer(request: JobRequest, idempotency_key: str | None = Header(default=None)):
        await asyncio.to_thread(validate_input, request)
        job = await asyncio.to_thread(store.submit, request, idempotency_key)
        REQUESTS.labels("accepted").inc()
        while job["state"] not in ("succeeded", "failed", "expired", "cancelled"):
            await asyncio.sleep(0.02)
            job = await asyncio.to_thread(store.get, job["id"])
        return job

    return app
