# API Reference

Inferno exposes a small, versioned HTTP API for managing models and serving inference traffic. All endpoints speak JSON unless otherwise noted. This guide lists the supported routes, payload schemas, and error behaviors so you can integrate the server safely in production.

## Conventions
- **Content-Type**: Clients should send `application/json` unless using binary upload helpers.
- **Errors**: Validation failures return `422 Unprocessable Entity` with descriptive `detail` messages. Missing models return `404`.
- **Timeouts**: Per-request timeouts are enforced via the `timeout_ms` field in the predict API.
- **Authentication**: Inferno does not ship with built-in auth. Use an API gateway, service mesh, or FastAPI middleware if you need authentication/authorization.

## Prediction

### `POST /v1/models/{name}:predict`
Submit batched inference requests against a loaded model runner.

**Path Parameters**
- `name` (string): Logical model name. Must correspond to an active or loaded model.

**Request Body**
```json
{
  "inputs": {
    "<tensor-name>": {
      "dtype": "float32",
      "shape": [2, 4],
      "data": [[1, 2, 3, 4], [4, 3, 2, 1]]
    }
  },
  "outputs": ["probs"],
  "timeout_ms": 2000
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `inputs` | `object` | ✓ | Map of tensor names to payloads. Each payload must include `dtype`, `shape`, and either `data` (JSON nested lists) or `base64` (contiguous binary). |
| `outputs` | `array[string]` | ✗ | Optional list restricting returned outputs. Unknown names trigger `422`. |
| `timeout_ms` | `integer` | ✗ | Positive timeout in milliseconds for batching and execution. Defaults to `2000`.

Each tensor payload (`TensorIn`) obeys:
- `dtype`: one of `float32`, `float64`, `int64`, `int32`, `int16`, `int8`, `uint8`, `bool`.
- `shape`: list of non-negative integers.
- Exactly one of `data` or `base64` must be supplied.

**Responses**
- `200 OK`
```json
{
  "outputs": {
    "probs": {
      "dtype": "float32",
      "shape": [2, 4],
      "data": [[0.25, 0.25, 0.25, 0.25], [0.4, 0.1, 0.3, 0.2]]
    },
    "total": {
      "dtype": "float32",
      "shape": [1, 4],
      "data": [[0.65, 0.35, 0.55, 0.45]]
    }
  }
}
```
- `404 Not Found`: Runner unavailable (`{"detail": "model not found or not loaded"}`).
- `422 Unprocessable Entity`: Validation failure with helpful detail string or list (e.g., `"Missing required input(s): tokens. Expected inputs: tokens"`).

## Model Administration

### `GET /v1/models`
List known models with their active versions and versions marked as loaded. When Redis is configured, the response reflects the shared state across all replicas, and the background reconciler on each pod keeps local runners aligned with it; otherwise it reflects the local in-memory view.

**Response** (`200 OK`)
```json
{
  "models": {
    "toy": {
      "active_version": 2,
      "loaded_versions": [2],
      "is_active_loaded": true
    },
    "python": {
      "active_version": 1,
      "loaded_versions": [1],
      "is_active_loaded": true
    }
  }
}
```
- `active_version`: the version selected for inference when no version override is supplied.
- `loaded_versions`: versions currently tracked as loaded; pods load them lazily if missing.
- `is_active_loaded`: `true` when the active version is part of `loaded_versions`.

### `GET /v1/models/{name}/active`
Return the active version metadata for a single model.

**Response** (`200 OK`)
```json
{
  "name": "toy",
  "active_version": 2,
  "is_loaded": true,
  "loaded_versions": [1, 2]
}
```
- `is_loaded`: mirrors `true` when the active version is tracked as loaded.
- `loaded_versions`: convenience list for clients that need to inspect all loaded revisions.

### `GET /v1/models/{name}`
Fetch metadata for a specific model. Triggers lazy load if the model has not been loaded yet.

**Response** (`200 OK`)
```json
{
  "name": "toy",
  "version": 1,
  "signature": {
    "inputs": [
      {"name": "tokens", "dtype": "int64", "shape": ["batch", 128]},
      {"name": "mask", "dtype": "bool", "shape": ["batch", 128], "optional": true}
    ],
    "outputs": [
      {"name": "probs", "dtype": "float32", "shape": ["batch", 4]}
    ]
  }
}
```

Errors: `404` if the model does not exist on disk.

### `POST /v1/models:load`
Load a model version into memory and register a runner. When Redis is enabled the shared state is updated so other replicas pick up the same active and loaded metadata via their background reconciler.

**Request Body**
```json
{ "name": "toy", "version": 2 }
```
- `name` (string, required): Model name; must be non-empty.
- `version` (integer, required): Positive integer version available in the repository.

**Responses**
- `200 OK`: `{ "loaded": true }`
- `404`: Model artifacts missing.
- `422`: Invalid request payload (e.g., blank name or non-positive version).

### `POST /v1/models:unload`
Stop a runner and unload a model version. Redis-backed deployments propagate the removal to all replicas, and their reconcilers stop the corresponding runners.

**Request Body**
```json
{ "name": "toy", "version": 1 }
```
**Responses**
- `200 OK`: `{ "unloaded": true }`
- `422`: Invalid payload.

> Unloading a non-existent runner is a no-op and still returns success.

## Health

### `GET /health/live`
Simple process liveness probe. Always returns `200` with `{ "status": "ok" }` while the application is running.

### `GET /health/ready`
Readiness probe tied to the model runners.

**Response** (`200 OK`)
```json
{ "ready": true }
```
- `ready`: `true` when runners have successfully started and the `READY` metric gauge equals `1`.

## Metrics

### `GET /metrics`
Prometheus exposition endpoint. Returns plaintext (`text/plain; version=0.0.4`) containing counters, histograms, and gauges such as:
- `infer_requests_total{model="toy",route="predict"}`
- `infer_latency_seconds_bucket{model="toy",le="0.08"}`
- `infer_batch_size` histogram
- `infer_exceptions_total{model="toy",route="predict",exception="ValueError"}`
- `model_loaded{model="toy",version="1"}`

Scrape this endpoint on the same port as the FastAPI app to integrate with your monitoring stack.

## Error Payload Format
FastAPI serializes validation errors as a list of objects:
```json
[
  {
    "loc": ["body", "inputs", "tokens", "dtype"],
    "msg": "unsupported dtype 'float16'. Supported dtypes: float32, float64, int16, int32, int64, int8, uint8, bool",
    "type": "value_error"
  }
]
```
Runtime validation errors raised by Inferno return a simple object:
```json
{ "detail": "Unexpected input(s) provided: mask. Valid inputs: tokens" }
```

Use these messages to surface actionable feedback in client applications or telemetry.
