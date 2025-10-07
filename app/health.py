from fastapi import APIRouter
from app.metrics import READY

router = APIRouter(prefix="/health")


@router.get("/live")
def live():
    return {"status": "ok"}


@router.get("/ready")
def ready():
    return {"ready": bool(READY._value.get())}
