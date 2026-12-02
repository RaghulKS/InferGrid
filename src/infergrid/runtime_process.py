"""Supervise only the worker-owned tensor runtime subprocess."""

import multiprocessing as mp
import os
import signal
import sys
import threading


def _child(pipe, manifest, root, provider, parent_pid):
    if sys.platform == "linux":
        import ctypes

        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != parent_pid:
            return
    from infergrid.runtimes import load_runtime

    runtime = None
    try:
        runtime = load_runtime(manifest, root, provider)
        pipe.send((True, None))
        while True:
            payloads = pipe.recv()
            if payloads is None:
                break
            try:
                pipe.send((True, runtime.infer_batch(payloads)))
            except Exception as exc:
                pipe.send((False, (type(exc).__name__, str(exc))))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            pipe.send((False, (type(exc).__name__, str(exc))))
        except (EOFError, BrokenPipeError):
            pass
    finally:
        if runtime:
            runtime.close()
        pipe.close()


class RuntimeProcess:
    def __init__(self, manifest, root, provider, timeout_s=30):
        context = mp.get_context("spawn")
        self.pipe, child_pipe = context.Pipe()
        self.process = context.Process(
            target=_child, args=(child_pipe, manifest, root, provider, os.getpid()), daemon=True
        )
        self.timeout_s = timeout_s
        self.lock = threading.Lock()
        self.closed = False
        self.process.start()
        child_pipe.close()
        try:
            self.receive()
        except BaseException:
            self.abort()
            raise

    def receive(self, timeout_s=None):
        try:
            available = self.pipe.poll(self.timeout_s if timeout_s is None else timeout_s)
            response = self.pipe.recv() if available else None
        except (EOFError, OSError):
            self.abort()
            raise RuntimeError("runtime subprocess connection lost") from None
        if not available:
            self.abort()
            raise TimeoutError("runtime subprocess exceeded execution budget")
        assert response is not None
        ok, value = response
        if not ok:
            category, message = value
            if category in ("ValueError", "TypeError", "FileNotFoundError"):
                raise ValueError(message)
            raise RuntimeError(f"{category}: {message}")
        return value

    def infer_batch(self, payloads, *, timeout_s=60):
        with self.lock:
            if self.closed:
                raise RuntimeError("runtime process stopped")
            try:
                self.pipe.send(payloads)
            except (EOFError, OSError):
                self.abort()
                raise RuntimeError("runtime subprocess connection lost") from None
            return self.receive(timeout_s)

    def abort(self):
        self.closed = True
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(2)
        self.pipe.close()

    def close(self):
        if self.closed:
            return
        try:
            self.pipe.send(None)
            self.process.join(2)
        except (OSError, EOFError):
            pass
        finally:
            self.abort()
            self.pipe.close()
