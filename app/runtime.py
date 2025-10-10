"""Runtime model execution helpers and batching-aware runner implementation.

The runtime orchestrates batching, tensor decoding/encoding, and metric
collection around model invocations. It serves as the core execution path for
both gRPC and HTTP inference requests.
"""

from __future__ import annotations
import time
import asyncio
import logging
import torch
from typing import Dict, Any, List, Optional
from app.repo import ModelRepository, LoadedModel
from app.signature import ModelConfig
from app.tensor_codec import decode_tensor, encode_tensor
from app.batcher import AsyncBatcher
from app.metrics import (
    INFER_REQUESTS,
    INFER_EXCEPTIONS,
    INFER_LATENCY,
    INFER_BATCH_SIZE,
)

log = logging.getLogger("runtime")


def _device_for(device: str) -> str:
    """Resolve a configured device string into a concrete backend.

    Args:
        device: Device name such as ``"cpu"``, ``"cuda"``, or ``"auto"``.

    Returns:
        Concrete device name supported by PyTorch.
    """
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class ModelRunner:
    """Execute inference requests for a single model version.

    Each runner owns a configurable :class:`AsyncBatcher` and enforces
    concurrency limits, request validation, and response serialization.
    """

    def __init__(self, repo: ModelRepository, cfg: ModelConfig, lm: LoadedModel):
        """Construct a model runner bound to a repository and configuration.

        Args:
            repo: Model repository managing loaded artifacts and metadata.
            cfg: Parsed model configuration for the runner.
            lm: Loaded model descriptor containing the executable object.
        """
        self.repo = repo
        self.cfg = cfg
        self.lm = lm
        self.sem = asyncio.Semaphore(cfg.concurrency.max_concurrency)
        codecs_cfg = cfg.codecs or {}
        self.default_codec = codecs_cfg.get("default", "base64")
        self.batcher = AsyncBatcher(
            cfg.batching.max_batch_size,
            cfg.batching.max_batch_latency_ms,
            self._handle_batch,
        )

    async def start(self) -> None:
        """Start the internal batcher to begin accepting requests."""
        await self.batcher.start()

    async def stop(self) -> None:
        """Stop the internal batcher, waiting for any in-flight tasks."""
        await self.batcher.stop()

    def _collate(self, items: List[Dict[str, Any]]):
        """Decode and collate individual payloads into per-request tensors.

        Args:
            items: Sequence of request payloads containing encoded tensors.

        Returns:
            Tuple of decoded per-request tensors and optional output filters.
        """
        # items: list of {"inputs": {...}, "want": [...]} per request
        per_request: List[Dict[str, torch.Tensor]] = []
        wants: List[Optional[List[str]]] = []
        for it in items:
            decoded: Dict[str, torch.Tensor] = {}
            payload_inputs = it["inputs"]
            for name, payload in payload_inputs.items():
                decoded[name] = decode_tensor(payload, default_codec=self.default_codec)
            per_request.append(decoded)
            wants.append(it.get("outputs"))
        return per_request, wants

    def _try_stack(self, per_request: List[Dict[str, torch.Tensor]]):
        """Attempt to stack per-request tensors into a batch tensor dict.

        Args:
            per_request: List of decoded tensor dictionaries per request.

        Returns:
            Dictionary of batched tensors or ``None`` when stacking fails.
        """
        if not per_request:
            return {}
        batched: Dict[str, torch.Tensor] = {}
        first_keys = set(per_request[0].keys())
        for req in per_request[1:]:
            if set(req.keys()) != first_keys:
                return None
        for name in first_keys:
            values = [req[name] for req in per_request]
            try:
                batched[name] = torch.stack(values, dim=0)
            except Exception:
                return None
        return batched

    def _split(self, outputs: Dict[str, torch.Tensor]) -> List[Dict[str, Any]]:
        """Split batched outputs back into individual serialized payloads.

        Args:
            outputs: Batched tensor dictionary produced by the model.

        Returns:
            List of serialized tensor payloads per request.
        """
        # assume first dim is batch
        n = next(iter(outputs.values())).shape[0]
        outs = []
        for i in range(n):
            single = {
                k: encode_tensor(v[i], codec=self.default_codec)
                for k, v in outputs.items()
            }
            outs.append(single)
        return outs

    def _forward(self, batch_inputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Run the model forward pass and normalize the output format.

        Args:
            batch_inputs: Batched inputs compatible with the model signature.

        Returns:
            Dictionary mapping output names to tensors.

        Raises:
            RuntimeError: When the model returns an unsupported structure.
        """
        mdl = self.lm.obj
        with torch.inference_mode():
            if isinstance(batch_inputs, dict):
                y = (
                    mdl(**batch_inputs)
                    if hasattr(mdl, "__call__")
                    else mdl.forward(**batch_inputs)
                )
            else:
                y = mdl(batch_inputs)
        # normalize outputs into dict[str, tensor]
        if isinstance(y, torch.Tensor):
            return {"output_0": y}
        if isinstance(y, (list, tuple)):
            return {f"output_{i}": t for i, t in enumerate(y)}
        if isinstance(y, dict):
            return y
        raise RuntimeError("Unsupported model output type")

    def _handle_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process a batch of request payloads and emit encoded responses.

        Args:
            items: Sequence of encoded request payload dictionaries.

        Returns:
            List of encoded responses with outputs aligned to inputs.

        Raises:
            Exception: Propagates any model execution errors encountered.
        """
        model_name = self.cfg.name
        route = "predict"
        INFER_REQUESTS.labels(model_name, route).inc(len(items))
        start = time.perf_counter()
        per_request, wants = self._collate(items)
        INFER_BATCH_SIZE.labels(model_name).observe(len(items))
        try:
            batch_inputs = self._try_stack(per_request)
            if batch_inputs is not None:
                outputs = self._forward(batch_inputs)
                took = time.perf_counter() - start
                INFER_LATENCY.labels(model_name).observe(took)
                per = self._split(outputs)
                final = []
                for want, single in zip(wants, per):
                    if want:
                        final.append({k: v for k, v in single.items() if k in want})
                    else:
                        final.append(single)
                return final

            # Fallback: execute requests individually when inputs cannot be stacked
            results: List[Dict[str, Any]] = []
            for want, single_inputs in zip(wants, per_request):
                outputs = self._forward(single_inputs)
                encoded = {
                    k: encode_tensor(v, codec=self.default_codec)
                    for k, v in outputs.items()
                }
                if want:
                    encoded = {k: v for k, v in encoded.items() if k in want}
                results.append(encoded)
            took = time.perf_counter() - start
            INFER_LATENCY.labels(model_name).observe(took)
            return results
        except Exception as e:
            INFER_EXCEPTIONS.labels(model_name, route, e.__class__.__name__).inc()
            raise

    async def predict(self, payload: Dict[str, Any], timeout_ms: int | None):
        """Submit a prediction payload and await the encoded response.

        Args:
            payload: Request payload containing inputs and optional output mask.
            timeout_ms: Optional timeout in milliseconds for the prediction.

        Returns:
            Encoded prediction response produced by the runner.
        """
        async with self.sem:
            return await asyncio.wait_for(
                self.batcher.submit(payload),
                timeout=None if not timeout_ms else timeout_ms / 1000.0,
            )
