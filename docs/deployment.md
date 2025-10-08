# Deployment Guide

This guide outlines production-ready deployment patterns for Inferno, covering runtime options, containerization, orchestration, and operational best practices.

## Runtime Options

Inferno is a FastAPI application. You can run it with the reference ASGI server (Uvicorn) or under a process manager such as Gunicorn.

### Development / Single-Node
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Enable autoreload (`--reload`) for local iteration only. In production, prefer a process manager with graceful restarts.

### Gunicorn + Uvicorn Workers
```bash
gunicorn app.main:app \
  -k uvicorn.workers.UvicornWorker \
  --workers 2 \
  --bind 0.0.0.0:8000
```
- Tune `--workers` based on CPU cores and concurrency needs.
- Combine with environment variables (`DEVICE`, `PRELOAD`, etc.) to control runtime behavior.
- Consider `--graceful-timeout` to allow in-flight batches to complete during deploys.

### Environment Configuration
Set environment variables to control model discovery and runtime behavior:
- `DEVICE=cpu` or `DEVICE=cuda`
- `REPO_ROOT=/models`
- `PRELOAD=false`
- `UVICORN_ACCESS_LOG=true`

Use `.env` files, systemd, or container orchestration secrets to manage these settings.

## Containerization

A Dockerfile is included at the repository root. A minimal build looks like:
```bash
docker build -t inferno:latest .
```
Key tips:
- Use build arguments to pin CUDA base images if deploying on GPUs.
- Copy model artifacts during the build or mount them at runtime.
- Expose port `8000` and configure health probes for `/health/live` and `/health/ready`.

### Sample `docker run`
```bash
docker run \
  --rm \
  -p 8000:8000 \
  -e DEVICE=cpu \
  -v $(pwd)/models:/app/models:ro \
  inferno:latest \
  gunicorn app.main:app -k uvicorn.workers.UvicornWorker --workers 2 --bind 0.0.0.0:8000
```

## Kubernetes Deployment

When deploying to Kubernetes or similar orchestrators:
- **Pods**: Run Gunicorn with multiple workers. Align container resources (`requests`/`limits`) with model memory and compute requirements.
- **Volumes**: Mount a `PersistentVolume` or object-store sync for the `models/` directory.
- **Config**: Inject environment variables via ConfigMaps or Secrets.
- **State Sharing**: Set `REDIS_URL` to point at a shared Redis instance so all replicas observe the same active/loaded model metadata.
- **Reconciliation**: Leave `STATE_RECONCILE_ENABLED=true` (default) so each pod polls Redis and loads or unloads runners automatically. Tune `STATE_RECONCILE_INTERVAL_S` to balance freshness and Redis load.
- **Probes**: Use HTTP probes:
  - Liveness: `GET /health/live`
  - Readiness: `GET /health/ready`
- **Horizontal Scaling**: Scale replicas horizontally; ensure models are replicated across volumes or retrieved on startup.
- **Rollouts**: Prefer rolling updates or blue/green. Ensure `PRELOAD=false` if startup times are long.

## Observability

### Metrics
- Scrape `GET /metrics` with Prometheus or a compatible collector.
- Track `infer_latency_seconds`, `infer_requests_total`, and `infer_exceptions_total` to identify regressions.

### Logging
- Logs are JSON-formatted and written to stdout. Capture them with your logging stack (e.g., Fluent Bit, Cloud Logging).
- Add correlation IDs or request metadata via middleware if required.

### Tracing (Optional)
- Integrate OpenTelemetry by wrapping the FastAPI application or using middleware. Instrument model forward passes if end-to-end tracing is needed.

## Scaling & Performance
- **Batching**: Tune `batching.max_batch_size` and `max_batch_latency_ms` per model to balance throughput vs. latency.
- **Concurrency**: Adjust `concurrency.max_concurrency` to avoid saturating GPUs/CPUs.
- **Timeouts**: Clients can set `timeout_ms`; configure upstream timeouts accordingly.
- **Hardware**: For GPU workloads, ensure containers run with appropriate drivers and that `torch.cuda.is_available()` reflects the desired device.

## Security & Networking
- Place Inferno behind an API gateway or service mesh to handle TLS, authentication, and rate limiting.
- Configure CORS or authorization middleware in FastAPI if exposing directly.
- Validate and sanitize upstream inputs; Inferno already enforces tensor schema validation, but business-specific checks may still be required.

## Upgrades & Versioning Strategy
- Upload new model versions under `models/<name>/<version>`.
- Use `POST /v1/models:load` to load the new version, test via canary traffic, then update clients to use the new version or swap the `active` mapping.
- Unload deprecated versions with `POST /v1/models:unload` once traffic has drained.
- Automate these steps via deployment pipelines or operator scripts.

## Disaster Recovery
- Keep model artifacts in a durable store (object storage, artifact registry) and automate replication to the runtime environment.
- Regularly back up configuration (`model.yaml`, environment settings) to ensure reproducible deployments.

By following these practices, you can operate Inferno reliably in production while keeping deployment workflows predictable and observable.

## Shared Model State

- When running a single instance, Inferno keeps track of active and loaded versions in-process.
- For multi-replica deployments, configure `REDIS_URL` (and optionally `REDIS_PREFIX`) so each pod reads and updates the same metadata. Administrative calls (`/v1/models:load`, `/v1/models:unload`) update Redis, and every pod consults it before resolving the active version for inference. When `STATE_RECONCILE_ENABLED` is true, a background loop periodically reloads or unloads runners so each pod converges on the desired versions; adjust `STATE_RECONCILE_INTERVAL_S` as needed.
- If you need to orchestrate rollouts manually, set `STATE_RECONCILE_ENABLED=false` and issue explicit load/unload calls to every replica.
- Redis connectivity issues fall back to raising request errors; make sure the dependency is part of your readiness checks when enabled.
