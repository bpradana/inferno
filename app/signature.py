from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List, Literal, Dict, Any

DType = Literal[
    "float32", "float64", "int64", "int32", "int16", "int8", "uint8", "bool"
]


class TensorDecl(BaseModel):
    name: str
    dtype: DType
    shape: List[str | int]  # allow keywords like 'batch' and '*' for dynamic
    optional: bool = False


class Signature(BaseModel):
    inputs: List[TensorDecl]
    outputs: List[TensorDecl]


class BatchingCfg(BaseModel):
    max_batch_size: int = 32
    max_batch_latency_ms: int = 8


class ConcurrencyCfg(BaseModel):
    max_concurrency: int = 4


class ModelConfig(BaseModel):
    name: str
    version: int
    format: Literal["torchscript", "python"] = "torchscript"
    entrypoint: str | None = None
    signature: Signature
    batching: BatchingCfg = Field(default_factory=BatchingCfg)
    concurrency: ConcurrencyCfg = Field(default_factory=ConcurrencyCfg)
    codecs: Dict[str, Any] | None = None
