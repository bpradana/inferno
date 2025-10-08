import pytest
from fastapi import HTTPException

from app.schemas import PredictRequest, TensorIn
from app.signature import (
    BatchingCfg,
    ConcurrencyCfg,
    ModelConfig,
    Signature,
    TensorDecl,
)
from app.validation import validate_predict_request


@pytest.fixture
def model_cfg():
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
        batching=BatchingCfg(max_batch_size=4, max_batch_latency_ms=1),
        concurrency=ConcurrencyCfg(max_concurrency=2),
        codecs={"default": "json"},
    )


def make_tensor(dtype="float32", shape=(4,), data=None):
    if data is None:
        data = list(range(1, shape[-1] + 1))
    return TensorIn.model_validate(
        {"dtype": dtype, "shape": list(shape), "data": data}
    )


def test_validate_predict_request_passes_for_valid_payload(model_cfg):
    req = PredictRequest.model_validate(
        {"inputs": {"tokens": make_tensor()}}
    )
    validate_predict_request(req, model_cfg)


def test_validate_predict_request_missing_required(model_cfg):
    req = PredictRequest.model_validate(
        {"inputs": {"mask": make_tensor()}}
    )
    with pytest.raises(HTTPException) as exc:
        validate_predict_request(req, model_cfg)
    assert "Missing required input" in exc.value.detail


def test_validate_predict_request_rejects_unexpected_inputs(model_cfg):
    req = PredictRequest.model_validate(
        {
            "inputs": {
                "tokens": make_tensor(),
                "junk": make_tensor(),
            }
        }
    )
    with pytest.raises(HTTPException) as exc:
        validate_predict_request(req, model_cfg)
    assert "Unexpected input(s)" in exc.value.detail


def test_validate_predict_request_checks_dtype(model_cfg):
    req = PredictRequest.model_validate(
        {
            "inputs": {
                "tokens": make_tensor(dtype="int64"),
            }
        }
    )
    with pytest.raises(HTTPException) as exc:
        validate_predict_request(req, model_cfg)
    assert "expects dtype 'float32'" in exc.value.detail


def test_validate_predict_request_checks_shape_rank(model_cfg):
    req = PredictRequest.model_validate(
        {
            "inputs": {
                "tokens": TensorIn.model_validate(
                    {
                        "dtype": "float32",
                        "shape": [2, 2],
                        "data": [[1.0, 2.0], [3.0, 4.0]],
                    }
                )
            }
        }
    )
    with pytest.raises(HTTPException) as exc:
        validate_predict_request(req, model_cfg)
    assert "expects 1 dimensions" in exc.value.detail


def test_validate_predict_request_checks_outputs(model_cfg):
    req = PredictRequest.model_validate(
        {
            "inputs": {"tokens": make_tensor()},
            "outputs": ["unknown"],
        }
    )
    with pytest.raises(HTTPException) as exc:
        validate_predict_request(req, model_cfg)
    assert "Unknown output" in exc.value.detail
