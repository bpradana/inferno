import base64

import pytest
from pydantic import ValidationError

from app.schemas import PredictRequest, TensorIn


def make_tensor(dtype="float32", shape=(2,), data=(1.0, 2.0)):
    return {"dtype": dtype, "shape": list(shape), "data": list(data)}


def test_tensorin_rejects_unknown_dtype():
    with pytest.raises(ValidationError) as exc:
        TensorIn.model_validate({"dtype": "float128", "shape": [1], "data": [1]})
    assert "unsupported dtype" in str(exc.value)


def test_tensorin_requires_data_or_base64():
    payload = {"dtype": "float32", "shape": [2]}
    with pytest.raises(ValidationError) as exc:
        TensorIn.model_validate(payload)
    assert "tensor payload must include either" in str(exc.value)

    payload = {"dtype": "float32", "shape": [2], "data": [1, 2], "base64": "AAAA"}
    with pytest.raises(ValidationError) as exc:
        TensorIn.model_validate(payload)
    assert "either 'data' or 'base64'" in str(exc.value)


def test_tensorin_validates_base64_size():
    payload = {
        "dtype": "float32",
        "shape": [2],
        "base64": base64.b64encode(b"\x00\x00").decode("ascii"),
    }
    with pytest.raises(ValidationError) as exc:
        TensorIn.model_validate(payload)
    assert "base64 payload size mismatch" in str(exc.value)


def test_predict_request_rejects_duplicate_outputs():
    tensor = TensorIn.model_validate(make_tensor())
    with pytest.raises(ValidationError) as exc:
        PredictRequest.model_validate(
            {"inputs": {"x": tensor}, "outputs": ["y", "y"]}
        )
    assert "duplicate output" in str(exc.value)


def test_predict_request_requires_positive_timeout():
    tensor = TensorIn.model_validate(make_tensor())
    with pytest.raises(ValidationError) as exc:
        PredictRequest.model_validate(
            {"inputs": {"x": tensor}, "timeout_ms": 0}
        )
    assert "timeout_ms must be a positive integer" in str(exc.value)


def test_predict_request_requires_inputs():
    with pytest.raises(ValidationError) as exc:
        PredictRequest.model_validate({"inputs": {}})
    assert "inputs must include at least one tensor payload" in str(exc.value)
