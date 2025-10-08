from __future__ import annotations
import base64
import numpy as np
import torch
from typing import Dict, Any
from pydantic import BaseModel

DTYPE_MAP = {
    "float32": np.float32,
    "float64": np.float64,
    "int64": np.int64,
    "int32": np.int32,
    "int16": np.int16,
    "int8": np.int8,
    "uint8": np.uint8,
    "bool": np.bool_,
}
TORCH_DTYPE = {
    "float32": torch.float32,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


def decode_tensor(
    obj: Dict[str, Any] | BaseModel, default_codec: str | None = None
) -> torch.Tensor:
    if isinstance(obj, BaseModel):
        obj = obj.model_dump()
    dtype = obj["dtype"]
    shape = obj["shape"]
    b64 = obj.get("base64")
    if b64:
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=DTYPE_MAP[dtype]).reshape(shape)
    else:
        data = obj.get("data")
        if data is None:
            codec = default_codec or "json"
            raise ValueError(
                f"tensor payload missing data for codec '{codec}'"
            )
        arr = np.array(data, dtype=DTYPE_MAP[dtype]).reshape(shape)
    return torch.from_numpy(arr)


def encode_tensor(t: torch.Tensor, codec: str = "base64") -> Dict[str, Any]:
    t = t.detach().cpu().contiguous()
    arr = t.numpy()
    payload = {"dtype": str(arr.dtype), "shape": list(arr.shape)}
    if codec == "base64":
        raw = arr.tobytes(order="C")
        payload["base64"] = base64.b64encode(raw).decode("ascii")
        return payload
    if codec == "json":
        payload["data"] = arr.tolist()
        return payload
    raise ValueError(f"unsupported tensor codec '{codec}'")
