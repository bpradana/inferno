from __future__ import annotations
import base64, numpy as np, torch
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


def decode_tensor(obj: Dict[str, Any] | BaseModel) -> torch.Tensor:
    if isinstance(obj, BaseModel):
        obj = obj.model_dump()
    dtype = obj["dtype"]
    shape = obj["shape"]
    b64 = obj.get("base64")
    if b64:
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=DTYPE_MAP[dtype]).reshape(shape)
    else:
        arr = np.array(obj["data"], dtype=DTYPE_MAP[dtype]).reshape(shape)
    return torch.from_numpy(arr)


def encode_tensor(t: torch.Tensor) -> Dict[str, Any]:
    t = t.detach().cpu().contiguous()
    arr = t.numpy()
    raw = arr.tobytes(order="C")
    b64 = base64.b64encode(raw).decode("ascii")
    return {"dtype": str(arr.dtype), "shape": list(arr.shape), "base64": b64}
