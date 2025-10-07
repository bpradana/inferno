from prometheus_client import Counter, Histogram, Gauge

INFER_REQUESTS = Counter("infer_requests_total", "Requests", ["model", "route"])
INFER_EXCEPTIONS = Counter(
    "infer_exceptions_total", "Exceptions", ["model", "route", "type"]
)
INFER_BATCH_SIZE = Histogram("infer_batch_size", "Batch sizes", ["model"])
INFER_LATENCY = Histogram("infer_latency_seconds", "Latency", ["model"])
MODEL_LOADED = Gauge("model_loaded", "Model loaded", ["model", "version"])
READY = Gauge("ready", "Service readiness")
