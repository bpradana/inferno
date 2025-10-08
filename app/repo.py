from __future__ import annotations
import yaml
import importlib
import torch
import logging
from pathlib import Path
from typing import Dict, Tuple
from app.signature import ModelConfig
from app.metrics import MODEL_LOADED

log = logging.getLogger("repo")


class LoadedModel:
    def __init__(self, cfg: ModelConfig, obj, device: str):
        self.cfg = cfg
        self.obj = obj
        self.device = device


class ModelRepository:
    def __init__(self, root: str, device: str):
        self.root = Path(root)
        self.device = device
        self.models: Dict[Tuple[str, int], LoadedModel] = {}
        self.active: Dict[str, int] = {}

    def _load_yaml(self, p: Path) -> ModelConfig:
        data = yaml.safe_load(p.read_text())
        return ModelConfig.model_validate(data)

    def _load_obj(self, cfg: ModelConfig, base: Path):
        if cfg.format == "torchscript":
            pt = base / "model.ts"
            if not pt.exists():
                # allow 'model.pt' too
                pt = base / "model.pt"
            obj = torch.jit.load(str(pt), map_location=self.device)
            obj.eval()
            return obj
        else:
            if not cfg.entrypoint:
                raise RuntimeError("python model requires entrypoint")
            mod_name, fn_name = cfg.entrypoint.split(":")
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, fn_name)
            obj = fn(device=self.device)
            obj.eval()
            return obj

    def discover(self):
        for name_dir in self.root.iterdir():
            if not name_dir.is_dir():
                continue
            versions = sorted(
                [
                    int(d.name)
                    for d in name_dir.iterdir()
                    if d.is_dir() and d.name.isdigit()
                ],
                reverse=True,
            )
            if not versions:
                continue
            self.active.setdefault(name_dir.name, versions[0])

    def load(self, name: str, version: int):
        base = self.root / name / str(version)
        cfg = self._load_yaml(base / "model.yaml")
        obj = self._load_obj(cfg, base)
        self.models[(name, version)] = LoadedModel(cfg, obj, self.device)
        self.active[name] = version
        MODEL_LOADED.labels(name, str(version)).set(1)

    def unload(self, name: str, version: int):
        if (name, version) in self.models:
            del self.models[(name, version)]
            MODEL_LOADED.labels(name, str(version)).set(0)

    def get(self, name: str, version: int | None = None) -> LoadedModel:
        if version is None:
            version = self.active.get(name)
        key = (name, version)
        if key not in self.models:
            self.load(name, version)  # lazy load
        return self.models[key]

    def list(self):
        out = {}
        for (name, version), lm in self.models.items():
            out.setdefault(name, []).append(version)
        for k in out:
            out[k].sort(reverse=True)
        return out
