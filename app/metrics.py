"""Prometheus metrics definitions for model serving observability.

Each metric is registered with Prometheus at import time so that it can be
instrumented across the application without additional setup.
"""

from prometheus_client import Counter, Histogram, Gauge

#: Total inference requests grouped by model and endpoint route.
INFER_REQUESTS = Counter("infer_requests_total", "Requests", ["model", "route"])
#: Total inference errors grouped by model, endpoint route, and exception type.
INFER_EXCEPTIONS = Counter(
    "infer_exceptions_total", "Exceptions", ["model", "route", "type"]
)
#: Observed batch size distribution per model.
INFER_BATCH_SIZE = Histogram("infer_batch_size", "Batch sizes", ["model"])
#: Latency histogram for inference execution, in seconds, per model.
INFER_LATENCY = Histogram("infer_latency_seconds", "Latency", ["model"])
#: Gauge tracking whether a given model version is currently loaded in memory.
MODEL_LOADED = Gauge("model_loaded", "Model loaded", ["model", "version"])
#: Gauge indicating whether the service is ready to handle traffic.
READY = Gauge("ready", "Service readiness")
