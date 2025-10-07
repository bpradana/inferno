# Inferno

Arbitrary inference server

## Concepts

- **Model Repository**: `models/<name>/<version>/model.pt|.ts` with `model.yaml` defining signature, batching, and adapters.
- **Signature**: Explicitly declares named inputs/outputs with `dtype`, `shape`, and optional `optional: true`.
- **Multi-Model**: Load multiple models concurrently. Hot-reload via `--watch` optional process manager or k8s rolling.
- **Dynamic Batching**: Per-model queue with latency+size triggers, and custom `collate`/`split` strategies.
- **Concurrency Control**: Per-model semaphore, max batch, timeout.
- **Codecs**: JSON and binary base64 (NCHW contiguous, little-endian). Small tensors via JSON; large tensors via `base64` field.
- **Tracing/Metrics**: Prometheus, request ids, structured logs, per-model histograms.
- **Health**: /health/live, /health/ready, per-model readiness, per-version state.
- **Admin**: List/load/unload models, get signatures.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Repository Layout

```
models/
  my_classifier/
    1/
      model.ts           # TorchScript or scripted nn.Module
      model.yaml         # signature + settings
    2/
      model.ts
      model.yaml
```

### Example `model.yaml`

```yaml
name: my_classifier
version: 1
format: torchscript            # torchscript | python
entrypoint: null               # for python format: "package.module:load_model"
batching:
  max_batch_size: 32
  max_batch_latency_ms: 8
concurrency:
  max_concurrency: 4
signature:
  inputs:
    - name: tokens
      dtype: int64
      shape: [batch, seq]      # dynamic dims: batch,*
    - name: mask
      dtype: int64
      shape: [batch, seq]
  outputs:
    - name: probs
      dtype: float32
      shape: [batch, num_classes]
codecs:
  default: json                # json | base64
```

## Predict

```bash
curl -s localhost:8000/v1/models/my_classifier:predict -X POST -H "content-type: application/json" -d '{
  "inputs": {
    "tokens": {"dtype":"int64","shape":[2,4],"data":[[1,2,3,4],[4,3,2,1]]},
    "mask":   {"dtype":"int64","shape":[2,4],"data":[[1,1,1,1],[1,1,1,1]]}
  },
  "outputs": ["probs"],
  "timeout_ms": 2000
}'
```

Binary codec:

```json
{
  "inputs": {
    "image": {"dtype":"float32","shape":[1,3,224,224],"base64":"<...>"}
  }
}
```

## Admin

- `GET /v1/models` — list loaded models and versions
- `GET /v1/models/{name}` — active version and signature
- `POST /v1/models:load` — body `{name, version}`
- `POST /v1/models:unload` — body `{name, version}`

## Metrics

- `GET /metrics` — Prometheus. Labels: model, route, status.
