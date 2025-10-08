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
    return {"active": s.repo.active, "loaded": s.repo.list()}


@router.get("/v1/models/{name}")
def model_info(name: str):
    s = Server.instance()
    lm = s.repo.get(name)  # lazy load
    return {
        "name": lm.cfg.name,
        "version": lm.cfg.version,
        "signature": lm.cfg.signature.model_dump(),
    }


@router.post("/v1/models:load")
def load_model(req: LoadModelRequest):
    s = Server.instance()
    s.repo.load(req.name, req.version)
    s.register_runner(req.name, req.version)
    return {"loaded": True}


@router.post("/v1/models:unload")
def unload_model(req: UnloadModelRequest):
    s = Server.instance()
    s.unload_runner(req.name, req.version)
    s.repo.unload(req.name, req.version)
    return {"unloaded": True}
