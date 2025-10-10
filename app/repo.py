"""Model repository abstraction for discovering, loading, and tracking models.

The repository class encapsulates file-system discovery, YAML configuration
parsing, and lazy loading of model artifacts. It collaborates with
:class:`~app.state.ModelStateStore` implementations to persist active and
loaded model state across processes.
"""

from __future__ import annotations
import yaml
import importlib
import importlib.util
import torch
import logging
import sys
from pathlib import Path
from typing import Dict, Tuple
from app.signature import ModelConfig
from app.metrics import MODEL_LOADED
from app.state import ModelStateStore, InMemoryStateStore

log = logging.getLogger("repo")


class LoadedModel:
    """Container for a resolved model object and its configuration metadata."""

    def __init__(self, cfg: ModelConfig, obj, device: str):
        """Initialize a loaded model descriptor.

        Args:
            cfg: Parsed configuration associated with the model version.
            obj: Loaded model object (TorchScript module or Python callable).
            device: Device name used to load the model.
        """
        self.cfg = cfg
        self.obj = obj
        self.device = device


class ModelRepository:
    """Manage model discovery, loading, and lifecycle bookkeeping."""

    def __init__(
        self,
        root: str,
        device: str,
        state_store: ModelStateStore | None = None,
    ):
        """Create a repository instance.

        Args:
            root: Root directory containing model subdirectories.
            device: Default device name used when loading models.
            state_store: Optional persistent state store for active and loaded
                versions. Defaults to :class:`InMemoryStateStore` when not
                provided.
        """
        self.root = Path(root)
        self.device = device
        self.models: Dict[Tuple[str, int], LoadedModel] = {}
        self.state_store: ModelStateStore = state_store or InMemoryStateStore()

    @property
    def active(self) -> Dict[str, int]:
        """Return the mapping of model names to currently active versions.

        Returns:
            Mapping of model identifiers to their active version numbers.
        """
        return self.state_store.get_active()

    def _load_yaml(self, p: Path) -> ModelConfig:
        """Load and validate a ``model.yaml`` file from disk.

        Args:
            p: Path to the ``model.yaml`` file.

        Returns:
            Parsed :class:`ModelConfig` instance.
        """
        data = yaml.safe_load(p.read_text())
        return ModelConfig.model_validate(data)

    def _load_obj(self, cfg: ModelConfig, base: Path):
        """Instantiate a model object based on configuration settings.

        TorchScript models are loaded directly; Python models are imported from
        a referenced entrypoint that is resolved relative to the model
        directory when needed.

        Args:
            cfg: Model configuration metadata.
            base: Directory containing the model version data.

        Returns:
            Loaded model object ready for inference.
        """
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
            mod = self._import_entrypoint_module(mod_name, base, cfg)
            fn = getattr(mod, fn_name)
            obj = fn(device=self.device)
            obj.eval()
            return obj

    def _import_entrypoint_module(self, mod_name: str, base: Path, cfg: ModelConfig):
        """Import a Python module specified by the configuration entrypoint.

        Args:
            mod_name: Dotted module path declared in the config.
            base: Directory for resolving relative imports.
            cfg: Model configuration used to namespace dynamically loaded modules.

        Returns:
            Imported module object.

        Raises:
            ImportError: If the module cannot be located or loaded.
        """
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            # Attempt to load module from the model directory when it's not on sys.path
            rel_path = Path(*mod_name.split("."))
            file_candidate = (base / rel_path).with_suffix(".py")
            package_candidate = base / rel_path / "__init__.py"

            if file_candidate.exists():
                location = file_candidate
            elif package_candidate.exists():
                location = package_candidate
            else:
                raise exc

            spec_name = (
                f"inferno_models.{cfg.name}.{cfg.version}.{mod_name.replace('.', '_')}"
            )
            spec = importlib.util.spec_from_file_location(spec_name, location)
            if spec is None or spec.loader is None:
                raise ImportError(
                    f"Unable to load module '{mod_name}' from '{location}'"
                )

            module = importlib.util.module_from_spec(spec)
            sys.modules[spec_name] = module
            spec.loader.exec_module(module)
            return module

    def discover(self):
        """Inspect the repository root and ensure each model has an active version."""
        active_map = self.state_store.get_active()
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
            if name_dir.name not in active_map:
                self.state_store.set_active(name_dir.name, versions[0])

    def load(self, name: str, version: int):
        """Load a model version into memory and mark it as active.

        Args:
            name: Model identifier.
            version: Version number within the model directory.
        """
        base = self.root / name / str(version)
        cfg = self._load_yaml(base / "model.yaml")
        obj = self._load_obj(cfg, base)
        self.models[(name, version)] = LoadedModel(cfg, obj, self.device)
        self.state_store.set_active(name, version)
        self.state_store.add_loaded(name, version)
        MODEL_LOADED.labels(name, str(version)).set(1)

    def unload(self, name: str, version: int):
        """Remove a model version from the in-memory cache and state store.

        Args:
            name: Model identifier.
            version: Version number being removed.
        """
        if (name, version) in self.models:
            del self.models[(name, version)]
            MODEL_LOADED.labels(name, str(version)).set(0)
        self.state_store.remove_loaded(name, version)

    def drop_local(self, name: str, version: int):
        """Remove a model from the in-memory cache without updating the store.

        Args:
            name: Model identifier.
            version: Version number being removed from memory.
        """
        if (name, version) in self.models:
            del self.models[(name, version)]
            MODEL_LOADED.labels(name, str(version)).set(0)

    def get(self, name: str, version: int | None = None) -> LoadedModel:
        """Fetch a loaded model, performing a lazy load when needed.

        Args:
            name: Model identifier.
            version: Desired version; defaults to active version when omitted.

        Returns:
            Loaded model descriptor containing configuration and model object.
        """
        if version is None:
            version = self.active.get(name)
        key = (name, version)
        if key not in self.models:
            self.load(name, version)  # lazy load
        return self.models[key]

    def list(self):
        """Return a mapping of loaded versions keyed by model name.

        Returns:
            Mapping of model identifiers to lists of loaded versions.
        """
        loaded = self.state_store.get_loaded()
        if loaded:
            return loaded
        # Fallback to local state when store empty
        out = {}
        for (name, version), lm in self.models.items():
            out.setdefault(name, []).append(version)
        for k in out:
            out[k].sort(reverse=True)
        return out
