# Compression and evaluation

```powershell
uv sync --extra evaluation
uv run python scripts/prepare_models.py --output artifacts --reference-only
uv run python scripts/prepare_models.py --output artifacts/iris --repetitions 30
```

Reference-only generation needs NumPy and produces `reference.npz` plus
`reference.manifest.json`. Full generation trains a 4→32→3 ReLU MLP on the public
Iris dataset, exports a self-contained dynamic-batch ONNX graph, and uses actual
ONNX Runtime dynamic and static INT8 quantization. This uses library algorithms;
InferGrid does not implement an original quantizer.

Seed 42 stratifies 150 records into 90 training, 30 calibration and 30 held-out
evaluation records. Static calibration never uses the test split. FP32, dynamic
INT8 and static INT8 are the same architecture. Inputs are real Iris measurements.
The dataset is tiny and cannot substantiate production quality or throughput.

`evaluation.json` retains raw per-batch timings, load time, artifact size, held-out
accuracy, maximum probability difference from the sklearn FP32 model, provider,
runtime versions, hardware, current commit and dirty-tree status. Initialization
and one warmup batch are excluded from timings. Reported throughput counts input
rows, not API requests. Small-sample P95/P99 estimates are explicitly unreliable.
`evaluation-inputs.npz` preserves held-out inputs, labels and baseline predictions.

The probability fidelity gate is a maximum absolute difference of 0.05, independent
of accuracy. This is a stated development fidelity target, not a clinical or
production acceptance standard. INT8 may fail it even if classification accuracy
holds. A failed quality gate must not be advertised as approved deployment quality.
Tiny INT8 graphs can grow because quantization metadata outweighs saved weights.
No general speedup or size reduction is assumed; compare the measured outputs.

The initial CPU experiment found increased INT8 file sizes and large probability
drift; preserve those negative findings. Generate final report evidence from a
committed source tree. No GPU, embedded-device, FP16 or vLLM quantization result is
implied by these CPU experiments. Those formats need separate supported hardware.

Licensing: InferGrid/generated model code is MIT; scikit-learn is BSD-3-Clause;
Iris data is CC-BY-4.0. Attribution: R. A. Fisher, *The use of multiple measurements
in taxonomic problems* (1936), distributed by the UCI Machine Learning Repository.
Sources: [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris),
[sklearn bundled datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-plants-dataset),
[ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
