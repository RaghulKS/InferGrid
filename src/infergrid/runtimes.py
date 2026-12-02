"""Small real inference backends. Optional framework imports remain lazy."""

import asyncio
import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZipFile

import numpy as np

from infergrid.artifacts import validate_onnx_structure, validate_snapshot, verify_integrity
from infergrid.contracts import ModelManifest, generation_payload
from infergrid.metrics import GENERATION_LATENCY, ITL, OUTPUT_TOKENS, TTFT


def tensor_inputs(payloads: list[dict], width: int, dtype=np.float32):
    if not payloads or len(payloads) > 128:
        raise ValueError("batch must contain 1 to 128 requests")
    arrays = []
    for payload in payloads:
        if set(payload) != {"inputs"}:
            raise ValueError("tensor payload requires only inputs")
        try:
            array = np.asarray(payload["inputs"], dtype=dtype)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("inputs must be a rectangular numeric matrix") from exc
        if array.ndim != 2 or array.shape[1] != width or not 1 <= len(array) <= 4096:
            raise ValueError(f"inputs require 1..4096 rows with {width} features")
        if not np.isfinite(array).all():
            raise ValueError("inputs must be finite")
        arrays.append(array)
    if sum(map(len, arrays)) > 16384:
        raise ValueError("batch exceeds 16384 tensor rows")
    return np.concatenate(arrays), [len(array) for array in arrays]


def tensor_results(output, sizes, width: int) -> list[dict]:
    output = np.asarray(output)
    if output.shape != (sum(sizes), width) or not np.isfinite(output).all():
        raise ValueError("runtime returned invalid output shape or non-finite values")
    result, start = [], 0
    for size in sizes:
        result.append({"outputs": output[start : start + size].tolist()})
        start += size
    return result


class ReferenceRuntime:
    """A real dense linear classifier with stable softmax; CPU development only."""

    def __init__(self, manifest: ModelManifest, path: Path):
        if manifest.precision != "fp32" or manifest.accelerator != "cpu":
            raise ValueError("reference runtime supports CPU fp32 only")
        with ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > 10_000_000:
                raise ValueError("reference model decompressed size exceeds 10 MB")
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != {"weights", "bias"}:
                raise ValueError("reference artifact requires weights and bias")
            self.weights = archive["weights"].astype(np.float32)
            self.bias = archive["bias"].astype(np.float32)
        if self.weights.shape != (manifest.input_width, manifest.output_width):
            raise ValueError("reference weight shape mismatch")
        if self.bias.shape != (manifest.output_width,):
            raise ValueError("reference bias shape mismatch")
        if not np.isfinite(self.weights).all() or not np.isfinite(self.bias).all():
            raise ValueError("reference parameters must be finite")
        self.manifest = manifest

    def infer_batch(self, payloads: list[dict]) -> list[dict]:
        inputs, sizes = tensor_inputs(payloads, self.manifest.input_width)
        logits = inputs @ self.weights + self.bias
        logits -= np.max(logits, axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return tensor_results(probabilities, sizes, self.manifest.output_width)

    def close(self):
        pass


class OnnxRuntime:
    def __init__(self, manifest: ModelManifest, path: Path, provider: str):
        if manifest.precision not in {"fp32", "fp16", "int8"}:
            raise ValueError("ONNX runtime supports fp32, fp16 and int8 artifacts")
        import onnx
        import onnxruntime as ort

        validate_onnx_structure(path)
        model = onnx.load_model(path, load_external_data=False)
        types = {tensor.data_type for tensor in model.graph.initializer}
        types.update(value.type.tensor_type.elem_type for value in model.graph.input)
        if manifest.precision not in {"fp32", "fp16", "int8"}:
            raise ValueError("unsupported ONNX precision")
        if manifest.precision == "int8" and not types & {
            onnx.TensorProto.INT8,
            onnx.TensorProto.UINT8,
        }:
            raise ValueError("INT8 manifest requires quantized tensor parameters")
        if manifest.precision == "fp16" and onnx.TensorProto.FLOAT16 not in types:
            raise ValueError("FP16 manifest requires half-precision tensors")
        if provider not in ort.get_available_providers():
            raise ValueError(f"execution provider unavailable: {provider}")
        if provider == "CUDAExecutionProvider" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory="")
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("INFERGRID_ORT_THREADS", "1"))
        options.inter_op_num_threads = 1
        if not 1 <= options.intra_op_num_threads <= 128:
            raise ValueError("INFERGRID_ORT_THREADS must be 1..128")
        providers = (
            [(provider, {"use_tf32": "0"})] if provider == "CUDAExecutionProvider" else [provider]
        )
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        self.session.disable_fallback()
        if self.session.get_providers()[0] != provider:
            raise ValueError(f"requested provider failed to initialize: {provider}")
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].type not in {"tensor(float)", "tensor(float16)"}:
            raise ValueError("ONNX model requires one floating-point tensor input")
        self.input = inputs[0]
        if len(self.input.shape) != 2 or self.input.shape[1] != manifest.input_width:
            raise ValueError("ONNX input width mismatch")
        if isinstance(self.input.shape[0], int):
            raise ValueError("ONNX model must have a dynamic batch dimension")
        self.output = next(
            (
                output
                for output in self.session.get_outputs()
                if len(output.shape) == 2 and output.shape[1] == manifest.output_width
            ),
            None,
        )
        if self.output is None:
            raise ValueError("ONNX model requires a dense [batch, output_width] output")
        self.manifest = manifest
        self.provider = provider
        self.threads = options.intra_op_num_threads

    def infer_batch(self, payloads: list[dict]) -> list[dict]:
        dtype = np.float16 if self.input.type == "tensor(float16)" else np.float32
        inputs, sizes = tensor_inputs(payloads, self.manifest.input_width, dtype)
        assert self.output is not None
        output = self.session.run([self.output.name], {self.input.name: inputs})[0]
        return tensor_results(output, sizes, self.manifest.output_width)

    def close(self):
        self.session = None


class VllmRuntime:
    """Adapter to an operator-launched vLLM server; vLLM owns continuous batching."""

    def __init__(self, manifest: ModelManifest, path: Path, root: str | Path):
        import httpx

        index = validate_snapshot(path, root)
        endpoint = os.environ.get("INFERGRID_VLLM_URL", "http://127.0.0.1:18080/v1")
        parsed = urlparse(endpoint)
        if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
            raise ValueError("invalid trusted vLLM endpoint")
        if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("plaintext vLLM endpoint must use loopback")
        token = os.environ.get("INFERGRID_VLLM_TOKEN", "")
        self.endpoint = endpoint.rstrip("/") + "/"
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.client = httpx.Client(
            base_url=self.endpoint,
            timeout=60,
            trust_env=False,
            headers=self.headers,
        )
        self.model = index["model"]
        try:
            response = self.client.get("models")
            response.raise_for_status()
            if self.model not in {item["id"] for item in response.json()["data"]}:
                raise ValueError("vLLM server does not advertise the pinned model")
        except Exception:
            self.client.close()
            raise

    def _request(self, payload: dict) -> dict:
        return {"model": self.model, **generation_payload(payload)}

    def infer_batch(self, payloads: list[dict]) -> list[dict]:
        results = []
        for payload in payloads:
            began = time.monotonic()
            response = self.client.post("completions", json=self._request(payload))
            response.raise_for_status()
            data = response.json()
            results.append(self.generation_result(data, began))
        return results

    @staticmethod
    def generation_result(data, began):
        usage = data.get("usage") or {}
        tokens = usage.get("completion_tokens")
        if type(tokens) is int and tokens >= 0:
            OUTPUT_TOKENS.inc(tokens)
        GENERATION_LATENCY.observe(time.monotonic() - began)
        return {"text": data["choices"][0]["text"], "usage": usage}

    async def ainfer(self, payload: dict, timeout_s: float):
        """A cancelled job closes its own HTTP transport without affecting peers."""
        import httpx

        if not np.isfinite(timeout_s) or not 0 < timeout_s <= 86400:
            raise ValueError("generation timeout must be positive and at most 86400 seconds")
        request = self._request(payload)
        began = time.monotonic()
        async with asyncio.timeout(timeout_s):
            async with httpx.AsyncClient(
                base_url=self.endpoint,
                headers=self.headers,
                timeout=timeout_s,
                trust_env=False,
            ) as client:
                response = await client.post("completions", json=request)
                response.raise_for_status()
                data = response.json()
                return self.generation_result(data, began)

    def stream(self, payload: dict):
        began, first, last, usage = time.monotonic(), None, None, {}
        with self.client.stream(
            "POST",
            "completions",
            json={
                **self._request(payload),
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    event = json.loads(line[6:])
                    if event.get("usage"):
                        usage = event["usage"]
                    if any(choice.get("text") for choice in event.get("choices", [])):
                        last = time.monotonic()
                        if first is None:
                            first = last
                            TTFT.observe(first - began)
                    yield event
        tokens = usage.get("completion_tokens")
        if type(tokens) is int and tokens >= 0:
            OUTPUT_TOKENS.inc(tokens)
            if tokens > 1 and first is not None and last is not None:
                ITL.observe((last - first) / (tokens - 1))
        GENERATION_LATENCY.observe(time.monotonic() - began)

    def close(self):
        self.client.close()


def load_runtime(manifest: ModelManifest, root: str | Path, provider="CPUExecutionProvider"):
    path = verify_integrity(manifest, root)
    if manifest.runtime == "reference":
        return ReferenceRuntime(manifest, path)
    if manifest.runtime == "onnx":
        return OnnxRuntime(manifest, path, provider)
    return VllmRuntime(manifest, path, root)
