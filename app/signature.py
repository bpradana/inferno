"""Model signature declarations shared between metadata and runtime validation."""

from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List, Literal, Dict, Any

DType = Literal[
    "float32", "float64", "int64", "int32", "int16", "int8", "uint8", "bool"
]


class TensorDecl(BaseModel):
    """Describe an input or output tensor expected by a model.

    Attributes:
        name: Logical tensor identifier used by clients.
        dtype: Element type; must match runtime expectations.
        shape: Expected tensor dimensions or symbolic placeholders.
        optional: Indicates whether the tensor may be omitted.
    """

    name: str
    dtype: DType
    shape: List[str | int]  # allow keywords like 'batch' and '*' for dynamic
    optional: bool = False


class Signature(BaseModel):
    """Collection of tensor declarations defining a model interface.

    Attributes:
        inputs: Tensors required as model inputs.
        outputs: Tensors emitted by the model.
    """

    inputs: List[TensorDecl]
    outputs: List[TensorDecl]


class BatchingCfg(BaseModel):
    """Configuration controlling request batching behavior.

    Attributes:
        max_batch_size: Upper bound on the number of items per batch.
        max_batch_latency_ms: Maximum wait time before forcing a flush.
    """

    max_batch_size: int = 32
    max_batch_latency_ms: int = 8


class ConcurrencyCfg(BaseModel):
    """Configuration governing concurrent request processing.

    Attributes:
        max_concurrency: Maximum number of in-flight requests.
    """

    max_concurrency: int = 4


class ModelConfig(BaseModel):
    """Full model configuration as declared in ``model.yaml`` files.

    Attributes:
        name: Logical identifier for the model.
        version: Monotonically increasing revision number.
        format: Indicates whether the model is TorchScript or Python based.
        entrypoint: Dotted path to the model factory for Python formats.
        signature: Declared inputs and outputs for validation.
        batching: Batching configuration parameters.
        concurrency: Concurrency configuration parameters.
        codecs: Optional overrides for tensor encoding defaults.
    """

    name: str
    version: int
    format: Literal["torchscript", "python"] = "torchscript"
    entrypoint: str | None = None
    signature: Signature
    batching: BatchingCfg = Field(default_factory=BatchingCfg)
    concurrency: ConcurrencyCfg = Field(default_factory=ConcurrencyCfg)
    codecs: Dict[str, Any] | None = None
