import base64

import numpy as np
import pytest
import torch

from app.tensor_codec import decode_tensor, encode_tensor


def test_decode_tensor_from_data():
    payload = {
        "dtype": "float32",
        "shape": [2],
        "data": [1.0, 2.0],
    }
    tensor = decode_tensor(payload)
    assert torch.is_tensor(tensor)
    assert tensor.shape == (2,)
    assert torch.allclose(tensor, torch.tensor([1.0, 2.0]))


def test_decode_tensor_from_base64():
    arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    b64 = base64.b64encode(arr.tobytes()).decode("ascii")
    payload = {"dtype": "int32", "shape": [2, 3], "base64": b64}
    tensor = decode_tensor(payload)
    assert tensor.shape == (2, 3)
    assert torch.equal(tensor, torch.from_numpy(arr))


def test_decode_tensor_requires_payload_content():
    payload = {"dtype": "float32", "shape": [1]}
    with pytest.raises(ValueError) as exc:
        decode_tensor(payload, default_codec="json")
    assert "tensor payload missing data" in str(exc.value)


def test_encode_tensor_json_roundtrip():
    tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    encoded = encode_tensor(tensor, codec="json")
    assert encoded["dtype"] == "float32"
    assert encoded["shape"] == [2, 2]
    assert encoded["data"] == [[1.0, 2.0], [3.0, 4.0]]
    decoded = decode_tensor(encoded)
    assert torch.allclose(decoded, tensor)


def test_encode_tensor_base64_roundtrip():
    tensor = torch.tensor([1, 2, 3], dtype=torch.int16)
    encoded = encode_tensor(tensor, codec="base64")
    assert "base64" in encoded and "data" not in encoded
    decoded = decode_tensor(encoded)
    assert torch.equal(decoded, tensor)


def test_encode_tensor_rejects_unknown_codec():
    tensor = torch.tensor([1.0])
    with pytest.raises(ValueError) as exc:
        encode_tensor(tensor, codec="unsupported")
    assert "unsupported tensor codec" in str(exc.value)
