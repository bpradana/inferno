"""Application entrypoint bootstrapping the FastAPI app and lifecycle hooks.

The module configures logging, wires routes, and exposes an ASGI application
that can be picked up by Uvicorn or any other ASGI server. It also integrates
Prometheus metrics exposure on ``/metrics``.
"""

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
    """Start and stop the singleton server around application lifespan.

    Args:
        app: FastAPI application instance requesting lifecycle management.

    Raises:
        Exception: Propagates exceptions raised during startup or shutdown.
    """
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
    """Create and configure the ASGI application instance.

    The function wires up routers, configures the health endpoints, and binds
    the lifespan context manager that ensures the server boots correctly.

    Returns:
        Ready-to-serve FastAPI application.
    """
    application = FastAPI(
        title="PyTorch Model Server", version="2.0.0", lifespan=lifespan
    )
    application.include_router(health.router)
    application.include_router(api.router)
    return application


app = create_app()


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    """Expose Prometheus metrics via the default text format."""
    data = generate_latest()
    return PlainTextResponse(data, media_type=CONTENT_TYPE_LATEST)
