#!/usr/bin/env python3
"""Generate a TorchScript recommender model artifact and configuration."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
import yaml
from torch import Tensor, nn


class SessionRankingModel(nn.Module):
    """Tiny ranking network used for inference smoke tests."""

    def __init__(
        self, user_dim: int, item_dim: int, hidden_dim: int, num_items: int
    ) -> None:
        super().__init__()
        self.user_proj = nn.Linear(user_dim, hidden_dim)
        self.item_proj = nn.Linear(item_dim, hidden_dim)
        self.interaction = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(p=0.05)
        self.output = nn.Linear(hidden_dim, num_items)

    def forward(
        self, user_features: Tensor, item_features: Tensor
    ) -> Dict[str, Tensor]:
        user_repr = torch.relu(self.user_proj(user_features))
        item_repr = torch.relu(self.item_proj(item_features))
        combined = torch.cat((user_repr, item_repr), dim=1)
        hidden = torch.relu(self.interaction(combined))
        hidden = self.dropout(hidden)
        logits = self.output(hidden)
        scores = torch.softmax(logits, dim=-1)
        return {"scores": scores}


def dump_yaml(target: Path, content: dict) -> None:
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(content, handle, sort_keys=False)


def build_config(
    name: str, version: int, user_dim: int, item_dim: int, num_items: int
) -> dict:
    return {
        "name": name,
        "version": version,
        "format": "torchscript",
        "signature": {
            "inputs": [
                {
                    "name": "user_features",
                    "dtype": "float32",
                    "shape": ["batch", user_dim],
                },
                {
                    "name": "item_features",
                    "dtype": "float32",
                    "shape": ["batch", item_dim],
                },
            ],
            "outputs": [
                {"name": "scores", "dtype": "float32", "shape": ["batch", num_items]},
            ],
        },
        "batching": {"max_batch_size": 32, "max_batch_latency_ms": 8},
        "concurrency": {"max_concurrency": 4},
        "codecs": {"default": "json"},
    }


def generate_model(
    output_dir: Path, *, user_dim: int, item_dim: int, hidden_dim: int, num_items: int
) -> None:
    model = SessionRankingModel(user_dim, item_dim, hidden_dim, num_items)
    model.eval()
    scripted = torch.jit.script(model)
    scripted.save(str(output_dir / "model.ts"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="Logical model name; determines output folder")
    parser.add_argument("version", type=int, help="Model version directory to populate")
    parser.add_argument(
        "--output-root", type=Path, default=Path("models"), help="Base models directory"
    )
    parser.add_argument(
        "--user-dim", type=int, default=128, help="Number of user feature columns"
    )
    parser.add_argument(
        "--item-dim", type=int, default=256, help="Number of item feature columns"
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=256, help="Hidden state width"
    )
    parser.add_argument(
        "--num-items", type=int, default=50, help="Number of items to score"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Allow replacing existing artifacts"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    target_dir = args.output_root / args.name / str(args.version)
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / "model.ts"
    config_path = target_dir / "model.yaml"

    if not args.overwrite and (model_path.exists() or config_path.exists()):
        raise SystemExit(
            f"Artifacts already exist under {target_dir}. Use --overwrite to replace them."
        )

    generate_model(
        target_dir,
        user_dim=args.user_dim,
        item_dim=args.item_dim,
        hidden_dim=args.hidden_dim,
        num_items=args.num_items,
    )

    config = build_config(
        args.name, args.version, args.user_dim, args.item_dim, args.num_items
    )
    dump_yaml(config_path, config)

    print(f"Saved TorchScript model to {model_path}")
    print(f"Wrote configuration to {config_path}")


if __name__ == "__main__":
    main()
