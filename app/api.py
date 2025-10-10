"""HTTP API endpoints exposing model inference and management operations.

The API surface closely mirrors the TensorFlow Serving and TorchServe style
endpoints, enabling clients to discover available models, manage lifecycle
events, and submit prediction requests. Each route delegates to the
singleton :class:`~app.server.Server` instance so that request handlers stay
thin and primarily focus on translating HTTP payloads into runtime calls.
"""

from fastapi import APIRouter, HTTPException

from app.schemas import (
    LoadModelRequest,
    PredictRequest,
    PredictResponse,
    UnloadModelRequest,
)
from app.server import Server
from app.validation import validate_predict_request

router = APIRouter()


@router.post("/v1/models/{name}:predict", response_model=PredictResponse)
async def predict(name: str, req: PredictRequest) -> PredictResponse:
    """Execute a prediction against the specified model.

    The request body is validated against the model signature before the call
    is forwarded to the runtime. A ``404`` is returned when the model is not
    known or not currently loaded.

    Args:
        name: Logical model name that maps to a repository entry.
        req: Fully validated prediction request payload.

    Raises:
        HTTPException: Raised with status ``404`` when no runner is registered
            or ``422`` when the payload fails validation.

    Returns:
        Serialized tensor outputs keyed by output names.
    """
    server = Server.instance()
    runner = server.get_runner(name)
    if not runner:
        raise HTTPException(status_code=404, detail="model not found or not loaded")
    validate_predict_request(req, runner.cfg)
    out = await runner.predict(
        {"inputs": req.inputs, "outputs": req.outputs}, req.timeout_ms
    )
    return PredictResponse(outputs=out)


@router.get("/v1/models")
def list_models() -> dict:
    """List all known models along with their active and loaded versions.

    Returns:
        Mapping with one entry per model describing versions and load state.
        The shape matches ``{"models": {name: {...}}}``.
    """
    s = Server.instance()
    active_map = dict(s.repo.active)
    loaded_map = s.repo.list()
    names = sorted({*active_map.keys(), *loaded_map.keys()})

    models = {}
    for name in names:
        active = active_map.get(name)
        loaded_versions = loaded_map.get(name, [])
        models[name] = {
            "active_version": active,
            "loaded_versions": loaded_versions,
            "is_active_loaded": (active in loaded_versions)
            if active is not None
            else False,
        }

    return {"models": models}


@router.get("/v1/models/{name}")
def model_info(name: str) -> dict:
    """Return configuration metadata for a lazily loaded model.

    Fetching model info will trigger a lazy load of the model's configuration
    if it is not already present in memory.

    Args:
        name: Model identifier within the repository.

    Returns:
        Model name, version, and declared signature.
    """
    s = Server.instance()
    lm = s.repo.get(name)  # lazy load
    return {
        "name": lm.cfg.name,
        "version": lm.cfg.version,
        "signature": lm.cfg.signature.model_dump(),
    }


@router.get("/v1/models/{name}/active")
def active_model_version(name: str) -> dict:
    """Report the active version of a model together with load state.

    Args:
        name: Model identifier within the repository.

    Raises:
        HTTPException: Raised with status ``404`` if no active version is
            recorded in the persistent state store.

    Returns:
        Active version metadata including whether the revision is loaded.
    """
    s = Server.instance()
    version = s.repo.active.get(name)
    if version is None:
        raise HTTPException(status_code=404, detail="model has no active version")

    loaded_versions = s.repo.list().get(name, [])
    return {
        "name": name,
        "active_version": version,
        "is_loaded": version in loaded_versions,
        "loaded_versions": loaded_versions,
    }


@router.post("/v1/models:load")
async def load_model(req: LoadModelRequest) -> dict:
    """Load a model version and start its runner if necessary.

    Args:
        req: Model name and version pair to activate.

    Returns:
        Confirmation payload indicating the load was triggered.
    """
    s = Server.instance()
    s.repo.load(req.name, req.version)
    s.register_runner(req.name, req.version)
    runner = s.get_runner(req.name, req.version)
    if runner:
        await runner.start()
    return {"loaded": True}


@router.post("/v1/models:unload")
async def unload_model(req: UnloadModelRequest) -> dict:
    """Unload a model version and tear down the associated runner.

    Args:
        req: Model name and version pair to unload.

    Returns:
        Confirmation payload indicating the unload was triggered.
    """
    s = Server.instance()
    runner = s.get_runner(req.name, req.version)
    if runner:
        await runner.stop()
    s.unload_runner(req.name, req.version)
    s.repo.unload(req.name, req.version)
    return {"unloaded": True}
