from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import api, health
from app.logging import configure_logging
from app.metrics import READY
from app.server import Server

configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    started = False
    server = Server.instance()
    try:
        await server.start()
        READY.set(1)
        started = True
        yield
    except Exception:
        READY.set(0)
        raise
    finally:
        if started:
            try:
                await server.stop()
            finally:
                READY.set(0)


def create_app() -> FastAPI:
    application = FastAPI(
        title="PyTorch Model Server", version="2.0.0", lifespan=lifespan
    )
    application.include_router(health.router)
    application.include_router(api.router)
    return application


app = create_app()


@app.get("/metrics")
def metrics():
    data = generate_latest()
    return PlainTextResponse(data, media_type=CONTENT_TYPE_LATEST)
