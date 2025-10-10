"""Request validation helpers comparing API payloads with model signatures."""

from __future__ import annotations

from typing import Dict, List

from fastapi import HTTPException

from app.schemas import PredictRequest
from app.signature import ModelConfig, TensorDecl


def _collect_input_decls(signature: List[TensorDecl]) -> Dict[str, TensorDecl]:
    """Normalize signature inputs into a dictionary keyed by tensor name.

    Args:
        signature: Sequence of declared input tensors.

    Returns:
        Mapping from tensor name to its declaration.
    """
    return {decl.name: decl for decl in signature}


def _validate_required_inputs(
    req: PredictRequest, decls: Dict[str, TensorDecl]
) -> None:
    """Ensure non-optional inputs declared by the model are present.

    Args:
        req: Incoming prediction request to validate.
        decls: Declared input tensors keyed by name.

    Raises:
        HTTPException: If required inputs are missing.
    """
    missing = [
        name
        for name, decl in decls.items()
        if not decl.optional and name not in req.inputs
    ]
    if missing:
        expected = ", ".join(sorted(decls))
        detail = (
            "Missing required input(s): "
            + ", ".join(sorted(missing))
            + (f". Expected inputs: {expected}" if expected else "")
        )
        raise HTTPException(status_code=422, detail=detail)


def _validate_unexpected_inputs(
    req: PredictRequest, decls: Dict[str, TensorDecl]
) -> None:
    """Check for request inputs that are not part of the signature.

    Args:
        req: Incoming prediction request to validate.
        decls: Declared input tensors keyed by name.

    Raises:
        HTTPException: If unexpected inputs are supplied.
    """
    unexpected = sorted(set(req.inputs) - set(decls))
    if unexpected:
        expected = ", ".join(sorted(decls))
        detail = (
            "Unexpected input(s) provided: "
            + ", ".join(unexpected)
            + (f". Valid inputs: {expected}" if expected else "")
        )
        raise HTTPException(status_code=422, detail=detail)


def _validate_input_shapes(req: PredictRequest, decls: Dict[str, TensorDecl]) -> None:
    """Verify tensor shapes and dtypes match the signature declarations.

    Args:
        req: Incoming prediction request to validate.
        decls: Declared input tensors keyed by name.

    Raises:
        HTTPException: If shapes or dtypes violate the signature.
    """
    messages: List[str] = []
    for name, tensor in req.inputs.items():
        decl = decls.get(name)
        if not decl:
            continue

        if tensor.dtype != decl.dtype:
            messages.append(
                f"input '{name}' expects dtype '{decl.dtype}' but received '{tensor.dtype}'"
            )

        expected_rank = len(decl.shape)
        actual_rank = len(tensor.shape)
        if expected_rank != actual_rank:
            messages.append(
                f"input '{name}' expects {expected_rank} dimensions but received {actual_rank}"
            )
            continue

        for dim_index, (expected_dim, actual_dim) in enumerate(
            zip(decl.shape, tensor.shape)
        ):
            if isinstance(expected_dim, int) and expected_dim != actual_dim:
                messages.append(
                    f"input '{name}' dimension {dim_index} expects size {expected_dim} but received {actual_dim}"
                )

    if messages:
        raise HTTPException(status_code=422, detail="; ".join(messages))


def _validate_outputs(req: PredictRequest, cfg: ModelConfig) -> None:
    """Ensure a request does not ask for outputs unknown to the signature.

    Args:
        req: Incoming prediction request to validate.
        cfg: Model configuration containing the signature.

    Raises:
        HTTPException: If outputs are requested that are not declared.
    """
    if not req.outputs:
        return
    available = {decl.name for decl in cfg.signature.outputs}
    unknown = sorted(set(req.outputs) - available)
    if unknown:
        detail = (
            "Unknown output(s) requested: "
            + ", ".join(unknown)
            + (
                f". Available outputs: {', '.join(sorted(available))}"
                if available
                else ""
            )
        )
        raise HTTPException(status_code=422, detail=detail)


def validate_predict_request(req: PredictRequest, cfg: ModelConfig) -> None:
    """Validate a prediction request against the model configuration.

    Args:
        req: Prediction request supplied by the client.
        cfg: Model configuration used for validation.

    Raises:
        HTTPException: If any validation step fails.
    """
    decls = _collect_input_decls(cfg.signature.inputs)
    _validate_required_inputs(req, decls)
    _validate_unexpected_inputs(req, decls)
    _validate_input_shapes(req, decls)
    _validate_outputs(req, cfg)
