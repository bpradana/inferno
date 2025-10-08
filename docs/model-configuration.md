# Model Packaging Guide

Inferno discovers and loads models from a filesystem repository. Each model is versioned and accompanied by a `model.yaml` file that declares how the runtime should execute it. This guide explains the expected directory structure, the configuration schema, and the validation rules enforced by the server.

## Repository Layout

```
models/
  <model-name>/
    <version>/
      model.yaml
      model.ts|model.pt|<python module>
      ... additional assets ...
```

- `<model-name>`: Unique identifier for the model family (e.g., `toy`, `classifier`).
- `<version>`: Integer version directory (e.g., `1`, `2`). Higher numbers can represent newer revisions.
- `model.yaml`: Required configuration describing runtime behavior.
- Model artifact: Either a TorchScript file (`model.ts` or `model.pt`) or Python module files referenced by the YAML `entrypoint`.

## Top-level Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | `str` | ✓ | Logical model name. Must match the directory name to avoid confusion. |
| `version` | `int` | ✓ | Model version, used when registering runners and resolving active versions. |
| `format` | `Literal["torchscript", "python"]` | ✓ | Execution strategy. TorchScript loads a serialized module; Python imports a callable factory. |
| `entrypoint` | `str` (nullable) | Conditional | Required when `format` is `python`. Must use ``module:function`` syntax. Ignored otherwise. |
| `signature` | `object` | ✓ | Declares inputs and outputs the model expects/produces. See [Signature](#signature) for details. |
| `batching` | `object` | Optional | Per-model batching thresholds. Defaults provided if omitted. |
| `concurrency` | `object` | Optional | Maximum number of in-flight batches for this model. |
| `codecs` | `object` | Optional | Codec configuration (e.g., default response encoding). |

### Format & Entrypoint
- **TorchScript (`format: torchscript`)**
  - The runtime looks for `model.ts`. If absent, it falls back to `model.pt`.
  - The script must expose a callable that accepts keyword parameters matching the input names declared in the signature.
  - The server executes the module with `torch.inference_mode()` and automatically stacks batched tensors along the first dimension.
- **Python (`format: python`)**
  - `entrypoint` must reference a function defined within the model package, e.g., ``model:build_model``.
  - The function receives `device` as a keyword argument (set by server settings) and must return an object that implements `eval()` and `__call__(**inputs)`.
  - The server handles dynamic batching and ensures outputs conform to tensor-like objects.

## Signature
The `signature` field comprises two lists: `inputs` and `outputs`. Each element describes a tensor contract using the schema below.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | `str` | ✓ | Logical tensor name referenced by clients. |
| `dtype` | One of `float32`, `float64`, `int64`, `int32`, `int16`, `int8`, `uint8`, `bool` | ✓ | Data type. Requests using unsupported dtypes are rejected. |
| `shape` | `list[str or int]` | ✓ | Ordered dimensions. Integers fix the size; strings (``batch``, ``*``, etc.) mark dynamic axes. Batch collators rely on the first dimension representing batch size. |
| `optional` | `bool` | Optional | Defaults to `false`. When `true`, the input may be omitted from requests. Outputs should not set `optional`. |

### Shape Semantics
- Use integers for static dimensions (e.g., `[128, 64]`).
- Use descriptive tokens for dynamic axes — common values are ``batch``, ``seq``, or ``*``.
- Requests are validated to ensure the provided tensor rank matches the signature. Static dimensions must match exactly; dynamic dimensions may vary per request.

### Output Expectations
- Outputs mirror the declared shape and dtype. When the model returns a `torch.Tensor` directly, Inferno wraps it as `output_0`. For named outputs, return a `dict` keyed by the declared names.
- Clients can request a subset of outputs via the `outputs` field in the predict request. Unknown names trigger a `422` error.

## Batching Configuration
```yaml
batching:
  max_batch_size: 32
  max_batch_latency_ms: 8
```
- `max_batch_size`: Upper bound for the number of requests merged into a single batch.
- `max_batch_latency_ms`: Maximum time (milliseconds) a request waits in the batch queue before being flushed.
- If omitted, defaults from `app.signature.BatchingCfg` are used (32 and 8 respectively).

## Concurrency Configuration
```yaml
concurrency:
  max_concurrency: 4
```
- Limits the number of concurrent batch executions for the model. Protects shared accelerators from overload.
- Defaults to `4` when unspecified.

## Codec Configuration
```yaml
codecs:
  default: base64
```
- `default`: Controls how tensors are encoded when responses are returned. Supported values are `"json"` and `"base64"`.
- Additional codec-specific options can be introduced in the future; unknown keys are ignored by the runtime.

## Validation Rules
Inferno performs several validations before executing a request:
- All tensors must provide exactly one payload source: either `data` (nested lists) or `base64`.
- `dtype` must be one of the supported values. Unsupported dtypes produce clear error messages.
- `shape` entries must be non-negative integers. The nested list depth must match the declared rank.
- Base64 payloads are checked against the expected byte length (`prod(shape) * dtype.itemsize`).
- Missing required inputs, unexpected tensor names, duplicate output requests, or non-positive timeouts result in `422` responses with actionable details.

Ensure your model exports data consistent with the declared signature to avoid runtime errors.

## TorchScript Example
```
models/toy/1/
  model.ts
  model.yaml
```
```yaml
name: toy
version: 1
format: torchscript
signature:
  inputs:
    - name: tokens
      dtype: float32
      shape: [batch, 4]
  outputs:
    - name: probs
      dtype: float32
      shape: [batch, 4]
```

## Python Example
```
models/recommender/1/
  model.py
  model.yaml
```
```yaml
name: recommender
version: 1
format: python
entrypoint: model:build
signature:
  inputs:
    - name: user_features
      dtype: float32
      shape: [batch, 128]
    - name: context
      dtype: float32
      shape: [batch, 16]
      optional: true
  outputs:
    - name: scores
      dtype: float32
      shape: [batch, 20]
batching:
  max_batch_size: 64
  max_batch_latency_ms: 10
concurrency:
  max_concurrency: 2
codecs:
  default: json
```
`model.py` should expose:
```python
def build(*, device: str):
    model = MyModule().to(device)
    model.eval()
    return model
```

## Versioning Tips
- Increment the `version` directory when making backward-incompatible changes.
- Use the administrative API (`POST /v1/models:load`) to activate new versions without restarting the service.
- Remove or archive old versions once traffic has drained to keep disk usage predictable.

For additional examples, inspect the sample model under `models/python/1` in this repository.
