import asyncio
import signal
from contextlib import asynccontextmanager

from infergrid.proto import control_pb2 as pb
from infergrid.worker import Worker, run_worker


async def test_registration_budget_starts_after_channel_readiness(tmp_path, monkeypatch):
    ready, registered = asyncio.Event(), asyncio.Event()

    class Connection:
        async def channel_ready(self):
            await ready.wait()

    class Stub:
        async def Register(self, request, **kwargs):
            assert ready.is_set() and kwargs["timeout"] == 5
            registered.set()
            worker.stop.set()
            return pb.RegisterResponse(session="test", heartbeat_interval_s=1)

        async def Drain(self, *args, **kwargs):
            return pb.Ack(accepted=True)

    @asynccontextmanager
    async def connection(*args):
        yield Connection()

    monkeypatch.setattr("infergrid.worker.channel", connection)
    monkeypatch.setattr("infergrid.worker.rpc.ControlPlaneStub", lambda *_: Stub())
    monkeypatch.setattr("infergrid.worker.discover", lambda *_: {"ram_available_bytes": 2**30})
    monkeypatch.setenv("INFERGRID_HEALTH_FILE", str(tmp_path / "health"))
    worker = Worker("unused", tmp_path, "connection-test")
    task = asyncio.create_task(worker.run())
    try:
        await asyncio.sleep(0.02)
        assert not registered.is_set()
        ready.set()
        await asyncio.wait_for(registered.wait(), 1)
        worker.stop.set()
        await asyncio.wait_for(task, 1)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_shutdown_during_connection_failure_does_not_restart(monkeypatch):
    callbacks, instances = {}, []
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda sig, fn: callbacks.__setitem__(sig, fn))

    class UnreachableWorker:
        def __init__(self, *args, **kwargs):
            self.stop = asyncio.Event()
            instances.append(self)

        async def run(self):
            callbacks[signal.SIGTERM]()
            raise TimeoutError("controlled connection failure")

    monkeypatch.setattr("infergrid.worker.Worker", UnreachableWorker)
    await asyncio.wait_for(run_worker("unused", "unused", "test"), 0.5)
    assert len(instances) == 1 and instances[0].stop.is_set()
