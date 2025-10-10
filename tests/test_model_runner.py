import asyncio
from unittest.mock import MagicMock

import pytest
import torch

from app.repo import LoadedModel, ModelRepository
from app.runtime import ModelRunner
from app.schemas import TensorIn
from app.signature import (
    BatchingCfg,
    ConcurrencyCfg,
    ModelConfig,
    Signature,
    TensorDecl,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, tokens, mask=None):
        del mask  # optional input should not affect outputs in dummy model
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
        probs = tokens.sum(dim=1, keepdim=True).repeat(1, 2)
        total = tokens.sum(dim=1, keepdim=True)
        return {"probs": probs, "total": total}


@pytest.fixture
def runner_cfg():
    return ModelConfig(
        name="dummy",
        version=1,
        signature=Signature(
            inputs=[
                TensorDecl(name="tokens", dtype="float32", shape=[4]),
                TensorDecl(name="mask", dtype="float32", shape=[4], optional=True),
            ],
            outputs=[
                TensorDecl(name="probs", dtype="float32", shape=[2]),
                TensorDecl(name="total", dtype="float32", shape=[1]),
            ],
        ),
        batching=BatchingCfg(max_batch_size=2, max_batch_latency_ms=5),
        concurrency=ConcurrencyCfg(max_concurrency=2),
        codecs={"default": "json"},
    )


def make_tensor(data):
    return TensorIn.model_validate({"dtype": "float32", "shape": [4], "data": data})


@pytest.mark.anyio
async def test_model_runner_batches_and_filters_outputs(runner_cfg):
    model = DummyModel()
    loaded = LoadedModel(runner_cfg, model, device="cpu")
    repo = MagicMock(spec=ModelRepository)
    runner = ModelRunner(repo, runner_cfg, loaded)
    await runner.start()
    try:
        payload_a = {
            "inputs": {"tokens": make_tensor([1.0, 2.0, 3.0, 4.0])},
            "outputs": None,
        }
        payload_b = {
            "inputs": {"tokens": make_tensor([0.5, 1.5, 2.5, 3.5])},
            "outputs": ["total"],
        }
        result_a, result_b = await asyncio.gather(
            runner.predict(payload_a, timeout_ms=200),
            runner.predict(payload_b, timeout_ms=200),
        )
        assert set(result_a.keys()) == {"probs", "total"}
        assert result_b == {"total": result_b["total"]}
        assert "probs" not in result_b
        probs = result_a["probs"]["data"]
        assert isinstance(probs, list) and len(probs) == 2
        assert result_a["probs"]["shape"] == [2]
        total_data = result_b["total"]["data"]
        assert isinstance(total_data, list) and len(total_data) == 1
    finally:
        await runner.stop()


@pytest.mark.anyio
async def test_model_runner_handles_optional_inputs(runner_cfg):
    model = DummyModel()
    loaded = LoadedModel(runner_cfg, model, device="cpu")
    repo = MagicMock(spec=ModelRepository)
    runner = ModelRunner(repo, runner_cfg, loaded)
    await runner.start()
    try:
        payload_without_optional = {
            "inputs": {"tokens": make_tensor([1.0, 2.0, 3.0, 4.0])},
            "outputs": None,
        }
        payload_with_optional = {
            "inputs": {
                "tokens": make_tensor([0.5, 1.5, 2.5, 3.5]),
                "mask": make_tensor([1.0, 1.0, 1.0, 1.0]),
            },
            "outputs": None,
        }
        result_a, result_b = await asyncio.gather(
            runner.predict(payload_without_optional, timeout_ms=200),
            runner.predict(payload_with_optional, timeout_ms=200),
        )
        assert set(result_a.keys()) == {"probs", "total"}
        assert set(result_b.keys()) == {"probs", "total"}
    finally:
        await runner.stop()
