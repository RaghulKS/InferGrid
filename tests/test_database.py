import asyncio

import grpc
import httpx
import pytest

from infergrid.api import create_app
from infergrid.database import StoreUnavailable, open_store
from infergrid.proto import control_pb2 as pb
from infergrid.proto import control_pb2_grpc as rpc
from infergrid.store import Store
from infergrid.transport import start_grpc


def test_explicit_sqlite_path_overrides_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERGRID_DATABASE_URL", "postgresql://unreachable/database")
    assert isinstance(open_store(tmp_path / "local.db"), Store)


def test_postgres_selected_lazily_from_environment(monkeypatch):
    from infergrid import postgres

    sentinel = object()
    monkeypatch.setenv("INFERGRID_DATABASE_URL", "postgresql://private/database")
    monkeypatch.setattr(postgres, "PostgresStore", lambda path, **kw: sentinel)
    assert open_store() is sentinel


async def test_outage_maps_to_503_and_recovery_loop_survives(tmp_path, monkeypatch):
    store = Store(tmp_path / "state.db")
    attempts = []
    real_counts = store.counts

    def unavailable():
        attempts.append(1)
        raise StoreUnavailable("private connection details must not escape")

    monkeypatch.setattr(store, "recover", unavailable)
    monkeypatch.setattr(store, "counts", unavailable)
    app = create_app(store, tmp_path / "artifacts", grpc_enabled=False)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/readyz")
            assert response.status_code == 503
            assert "private" not in response.text
            assert response.headers["Retry-After"] == "1"
            await asyncio.sleep(0.55)
            assert len(attempts) >= 2
            assert not app.state.recovery.done()
            monkeypatch.setattr(store, "recover", lambda: None)
            monkeypatch.setattr(store, "counts", real_counts)
            assert (await client.get("/readyz")).status_code == 200


async def test_database_failure_is_grpc_unavailable(tmp_path, monkeypatch):
    store = Store(tmp_path / "state.db")

    def unavailable(*args):
        raise StoreUnavailable("private database details")

    monkeypatch.setattr(store, "acquire", unavailable)
    server, port = await start_grpc(store, port=0)
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as connection:
            stub = rpc.ControlPlaneStub(connection)
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await stub.Acquire(pb.WorkerSession(worker_id="worker", session="session"))
            assert error.value.code() == grpc.StatusCode.UNAVAILABLE
            assert "private" not in error.value.details()
    finally:
        await server.stop(0)
