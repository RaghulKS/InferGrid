"""Small real inference backends. Optional framework imports remain lazy."""

import asyncio
import json
import os
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZipFile

import numpy as np

from infergrid.artifacts import validate_onnx_structure, validate_snapshot, verify_integrity
from infergrid.contracts import ModelManifest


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
        if set(payload) - {"prompt", "max_tokens", "temperature", "seed"}:
            raise ValueError("unsupported generation parameter")
        if not isinstance(payload.get("prompt"), str) or not 1 <= len(payload["prompt"]) <= 32000:
            raise ValueError("prompt must contain 1..32000 characters")
        tokens = payload.get("max_tokens", 32)
        temperature = payload.get("temperature", 0)
        if type(tokens) is not int or not 1 <= tokens <= 2048:
            raise ValueError("max_tokens must be 1..2048")
        if not isinstance(temperature, int | float) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be 0..2")
        seed = payload.get("seed", 0)
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed must be an unsigned 32-bit integer")
        return {"model": self.model, **payload, "max_tokens": tokens, "temperature": temperature}

    def infer_batch(self, payloads: list[dict]) -> list[dict]:
        results = []
        for payload in payloads:
            response = self.client.post("completions", json=self._request(payload))
            response.raise_for_status()
            data = response.json()
            results.append({"text": data["choices"][0]["text"], "usage": data.get("usage", {})})
        return results

    async def ainfer(self, payload: dict, timeout_s: float):
        """A cancelled job closes its own HTTP transport without affecting peers."""
        import httpx

        if not np.isfinite(timeout_s) or not 0 < timeout_s <= 86400:
            raise ValueError("generation timeout must be positive and at most 86400 seconds")
        request = self._request(payload)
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
                return {"text": data["choices"][0]["text"], "usage": data.get("usage", {})}

    def stream(self, payload: dict):
        with self.client.stream(
            "POST", "completions", json={**self._request(payload), "stream": True}
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    yield json.loads(line[6:])

    def close(self):
        self.client.close()


def load_runtime(manifest: ModelManifest, root: str | Path, provider="CPUExecutionProvider"):
    path = verify_integrity(manifest, root)
    if manifest.runtime == "reference":
        return ReferenceRuntime(manifest, path)
    if manifest.runtime == "onnx":
        return OnnxRuntime(manifest, path, provider)
    return VllmRuntime(manifest, path, root)
