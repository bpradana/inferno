from __future__ import annotations
import time
import asyncio
import logging
import torch
from typing import Dict, Any, List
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
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class ModelRunner:
    def __init__(
        self, repo: ModelRepository, cfg: ModelConfig, lm: LoadedModel
    ):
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

    async def start(self):
        await self.batcher.start()

    async def stop(self):
        await self.batcher.stop()

    def _collate(self, items: List[Dict[str, Any]]):
        # items: list of {"inputs": {...}, "want": [...]} per request
        names = [t.name for t in self.cfg.signature.inputs]
        decoded = {n: [] for n in names}
        wants = []
        for it in items:
            x = it["inputs"]
            for n in names:
                if n in x:
                    decoded[n].append(
                        decode_tensor(x[n], default_codec=self.default_codec)
                    )
                else:
                    decoded[n].append(None)
            wants.append(it.get("outputs"))
        # stack where possible, leave None for optional
        batch = {}
        for n, lst in decoded.items():
            vals = [v for v in lst if v is not None]
            if len(vals) == len(lst):
                batch[n] = torch.stack(vals, dim=0)
            else:
                # ragged: place list
                batch[n] = vals
        return batch, wants

    def _split(self, outputs: Dict[str, torch.Tensor]) -> List[Dict[str, Any]]:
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

    def _handle_batch(
        self, items: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        model_name = self.cfg.name
        route = "predict"
        INFER_REQUESTS.labels(model_name, route).inc(len(items))
        start = time.perf_counter()
        batch_inputs, wants = self._collate(items)
        INFER_BATCH_SIZE.labels(model_name).observe(len(items))
        try:
            outputs = self._forward(batch_inputs)
            took = time.perf_counter() - start
            INFER_LATENCY.labels(model_name).observe(took)
            per = self._split(outputs)
            # respect requested outputs
            final = []
            for want, single in zip(wants, per):
                if want:
                    final.append({k: v for k, v in single.items() if k in want})
                else:
                    final.append(single)
            return final
        except Exception as e:
            INFER_EXCEPTIONS.labels(
                model_name, route, e.__class__.__name__
            ).inc()
            raise

    async def predict(self, payload: Dict[str, Any], timeout_ms: int | None):
        async with self.sem:
            return await asyncio.wait_for(
                self.batcher.submit(payload),
                timeout=None if not timeout_ms else timeout_ms / 1000.0,
            )
