"""Request and response schemas used by the public inference API.

The module encapsulates validation logic for tensor payloads and documents the
shape, dtype, and codec expectations for inference requests.
"""

from __future__ import annotations

import base64
import binascii
import math
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from app.tensor_codec import DTYPE_MAP


def _validate_nested_list_shape(data: Any, shape: List[int], dim: int = 0) -> None:
    """Ensure nested list depth and lengths match the declared tensor shape.

    Args:
        data: Nested list structure representing tensor values.
        shape: Expected shape for the tensor.
        dim: Current recursion depth corresponding to tensor dimension index.

    Raises:
        ValueError: If the nested list does not conform to the expected shape.
    """
    if not shape:
        if isinstance(data, list):
            raise ValueError(
                "expected a scalar value for tensor data but found a nested list"
            )
        return

    if not isinstance(data, list):
        raise ValueError(
            f"dimension {dim} expects {shape[0]} items represented as a list, "
            f"but got {type(data).__name__} instead"
        )

    if len(data) != shape[0]:
        raise ValueError(
            f"dimension {dim} expects exactly {shape[0]} items, received {len(data)}"
        )

    for idx, item in enumerate(data):
        _validate_nested_list_shape(item, shape[1:], dim + 1)


def _ensure_base64_matches_shape(encoded: str, shape: List[int], dtype: str) -> None:
    """Validate that a base64 payload length matches the declared tensor shape.

    Args:
        encoded: Base64-encoded tensor payload.
        shape: Expected tensor dimensions.
        dtype: Declared tensor dtype name.

    Raises:
        ValueError: If the payload is not valid base64 or the size mismatches.
    """
    try:
        raw = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise ValueError("invalid base64 tensor payload") from exc

    itemsize = np.dtype(DTYPE_MAP[dtype]).itemsize
    expected_items = math.prod(shape) if shape else 1
    expected_bytes = expected_items * itemsize
    actual_bytes = len(raw)
    if actual_bytes != expected_bytes:
        raise ValueError(
            "base64 payload size mismatch: expected "
            f"{expected_bytes} bytes for dtype '{dtype}' and shape {shape}, "
            f"but received {actual_bytes}"
        )


class TensorIn(BaseModel):
    """Tensor payload accepted by the inference API.

    Attributes:
        dtype: NumPy dtype name describing the element type.
        shape: Tensor dimensions; empty list denotes a scalar.
        data: Nested JSON-native list representation of the tensor.
        base64: Base64-encoded raw tensor bytes.
    """

    dtype: str
    shape: List[int]
    data: Optional[Any] = None
    base64: Optional[str] = None

    @field_validator("dtype")
    @classmethod
    def validate_dtype(cls, value: str) -> str:
        if value not in DTYPE_MAP:
            supported = ", ".join(sorted(DTYPE_MAP))
            raise ValueError(
                f"unsupported dtype '{value}'. Supported dtypes: {supported}"
            )
        return value

    @field_validator("shape")
    @classmethod
    def validate_shape(cls, value: List[int]) -> List[int]:
        for idx, dim in enumerate(value):
            if not isinstance(dim, int):
                raise ValueError(
                    f"shape entries must be integers, but element {idx} is {type(dim).__name__}"
                )
            if dim < 0:
                raise ValueError(
                    f"shape entries must be non-negative integers, but element {idx} is {dim}"
                )
        return value

    @model_validator(mode="after")
    def validate_payload(self) -> "TensorIn":
        has_data = self.data is not None
        has_base64 = self.base64 is not None

        if has_data and has_base64:
            raise ValueError("provide either 'data' or 'base64', not both")
        if not has_data and not has_base64:
            raise ValueError("tensor payload must include either 'data' or 'base64'")

        if has_data:
            _validate_nested_list_shape(self.data, self.shape)
        else:
            _ensure_base64_matches_shape(self.base64, self.shape, self.dtype)

        return self


class PredictRequest(BaseModel):
    """Request envelope for the ``predict`` RPC.

    Attributes:
        inputs: Mapping of tensor names to encoded tensor payloads.
        outputs: Optional list of desired output tensor names.
        timeout_ms: Optional client-provided prediction timeout in milliseconds.
    """

    inputs: Dict[str, TensorIn]
    outputs: Optional[List[str]] = None
    timeout_ms: Optional[int] = Field(default=2000)

    @field_validator("inputs")
    @classmethod
    def validate_inputs(cls, value: Dict[str, TensorIn]) -> Dict[str, TensorIn]:
        if not value:
            raise ValueError("inputs must include at least one tensor payload")
        for name in value:
            if not name.strip():
                raise ValueError("input tensor names must be non-empty strings")
        return value

    @field_validator("outputs")
    @classmethod
    def validate_outputs(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        if value is None:
            return value
        seen: set[str] = set()
        normalized: List[str] = []
        for name in value:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("output names must be non-empty strings")
            if name in seen:
                raise ValueError(
                    f"duplicate output '{name}' requested; remove duplicates"
                )
            seen.add(name)
            normalized.append(name)
        return normalized

    @field_validator("timeout_ms")
    @classmethod
    def validate_timeout(cls, value: Optional[int]) -> Optional[int]:
        if value is None:
            return value
        if value <= 0:
            raise ValueError("timeout_ms must be a positive integer")
        return value


class PredictResponse(BaseModel):
    """Response envelope returned by the ``predict`` RPC.

    Attributes:
        outputs: Mapping of output names to serialized tensors.
    """

    outputs: Dict[str, dict]


class LoadModelRequest(BaseModel):
    """Request body for instructing the server to load a model version.

    Attributes:
        name: Model identifier to load.
        version: Version number to activate and load.
    """

    name: str
    version: int

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model name must be a non-empty string")
        return value

    @field_validator("version")
    @classmethod
    def validate_version(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("model version must be a positive integer")
        return value


class UnloadModelRequest(BaseModel):
    """Request body for unloading an existing model version.

    Attributes:
        name: Model identifier to unload.
        version: Version number to remove.
    """

    name: str
    version: int

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model name must be a non-empty string")
        return value

    @field_validator("version")
    @classmethod
    def validate_version(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("model version must be a positive integer")
        return value
