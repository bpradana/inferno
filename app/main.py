from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from app.logging import configure_logging
from app.metrics import READY
from app.server import Server
from app import api, health

configure_logging()

app = FastAPI(title="PyTorch Model Server", version="2.0.0")
app.include_router(health.router)
app.include_router(api.router)


@app.on_event("startup")
async def startup():
    try:
        await Server.instance().start()
        READY.set(1)
    except Exception:
        READY.set(0)
        raise


@app.on_event("shutdown")
async def shutdown():
    await Server.instance().stop()


@app.get("/metrics")
def metrics():
    data = generate_latest()
    return PlainTextResponse(data, media_type=CONTENT_TYPE_LATEST)
