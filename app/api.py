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
async def predict(name: str, req: PredictRequest):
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
def list_models():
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
def model_info(name: str):
    s = Server.instance()
    lm = s.repo.get(name)  # lazy load
    return {
        "name": lm.cfg.name,
        "version": lm.cfg.version,
        "signature": lm.cfg.signature.model_dump(),
    }


@router.get("/v1/models/{name}/active")
def active_model_version(name: str):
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
async def load_model(req: LoadModelRequest):
    s = Server.instance()
    s.repo.load(req.name, req.version)
    s.register_runner(req.name, req.version)
    runner = s.get_runner(req.name, req.version)
    if runner:
        await runner.start()
    return {"loaded": True}


@router.post("/v1/models:unload")
async def unload_model(req: UnloadModelRequest):
    s = Server.instance()
    runner = s.get_runner(req.name, req.version)
    if runner:
        await runner.stop()
    s.unload_runner(req.name, req.version)
    s.repo.unload(req.name, req.version)
    return {"unloaded": True}
