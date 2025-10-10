"""Health probes used by orchestration layers to monitor the service.

The module exposes Kubernetes compatible ``/live`` and ``/ready`` endpoints so
that orchestrators can differentiate between liveness and readiness failures.
"""

from fastapi import APIRouter
from app.metrics import READY

router = APIRouter(prefix="/health")


@router.get("/live")
def live() -> dict[str, str]:
    """Return a simple liveness indicator.

    Returns:
        Dictionary with a constant ``"ok"`` status used to signal the process
        is running.
    """
    return {"status": "ok"}


@router.get("/ready")
def ready() -> dict[str, bool]:
    """Report readiness derived from the global ``READY`` gauge.

    Returns:
        Dictionary containing the readiness boolean based on background
        initialization and shutdown events.
    """
    return {"ready": bool(READY._value.get())}
