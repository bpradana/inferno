from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any


class TensorIn(BaseModel):
    dtype: str
    shape: List[int]
    data: Optional[Any] = None
    base64: Optional[str] = None


class PredictRequest(BaseModel):
    inputs: Dict[str, TensorIn]
    outputs: Optional[List[str]] = None
    timeout_ms: Optional[int] = Field(default=2000)


class PredictResponse(BaseModel):
    outputs: Dict[str, dict]


class LoadModelRequest(BaseModel):
    name: str
    version: int


class UnloadModelRequest(BaseModel):
    name: str
    version: int
