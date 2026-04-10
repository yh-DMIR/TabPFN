#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

V2_CHECKPOINTS = {
    "v2_default": "tabpfn-v2-classifier-v2_default.ckpt",
    "v2_base": "tabpfn-v2-classifier.ckpt",
    "v2_gn2p4bpt": "tabpfn-v2-classifier-gn2p4bpt.ckpt",
    "v2_llderlii": "tabpfn-v2-classifier-llderlii.ckpt",
    "v2_od3j1g5m": "tabpfn-v2-classifier-od3j1g5m.ckpt",
    "v2_vutqq28w": "tabpfn-v2-classifier-vutqq28w.ckpt",
    "v2_znskzxi4": "tabpfn-v2-classifier-znskzxi4.ckpt",
    "v2_finetuned_default": "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt",
    "v2_finetuned_znskzxi4": "tabpfn-v2-classifier-finetuned-znskzxi4-tvvss6bp.ckpt",
    "v2_finetuned_vutqq28w": "tabpfn-v2-classifier-finetuned-vutqq28w-boexhu6h.ckpt",
    "v2_finetuned_od3j1g5m": "tabpfn-v2-classifier-finetuned-od3j1g5m-4svepuy5.ckpt",
    "v2_finetuned_llderlii": "tabpfn-v2-classifier-finetuned-llderlii-oyd7ul21.ckpt",
    "v2_finetuned_gn2p4bpt": "tabpfn-v2-classifier-finetuned-gn2p4bpt-xp6f0iqb.ckpt",
}


def normalize_existing_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    try:
        path = path.resolve()
    except Exception:
        pass
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def resolve_source_path(model_path: str | None, checkpoint_version: str) -> str:
    if model_path:
        return str(normalize_existing_path(model_path))
    from tabpfn.model_loading import prepend_cache_path

    return prepend_cache_path(V2_CHECKPOINTS[checkpoint_version])


def default_output_path(
    source_path: str,
    output_path: str | None,
    checkpoint_version: str,
) -> Path:
    if output_path:
        return Path(output_path).expanduser()

    source_name = Path(source_path).name
    if source_name == "":
        source_name = V2_CHECKPOINTS[checkpoint_version]
    if not source_name.endswith(".ckpt"):
        source_name = f"{Path(source_name).stem}.ckpt"
    return REPO_ROOT / "ckpt" / "TabPFN-v2" / source_name


def load_source_metadata(source_path: Path) -> dict:
    import torch

    with torch.no_grad():
        checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(checkpoint).__name__}")
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export a loadable TabPFN v2 classifier checkpoint into the local ckpt directory."
        )
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument(
        "--checkpoint-version",
        default="v2_default",
        choices=sorted(V2_CHECKPOINTS),
    )
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    source_path_str = resolve_source_path(args.model_path, args.checkpoint_version)
    source_path = Path(source_path_str)
    output_path = default_output_path(
        source_path=source_path_str,
        output_path=args.output_path,
        checkpoint_version=args.checkpoint_version,
    )

    from tabpfn import TabPFNClassifier
    import torch

    estimator = TabPFNClassifier(
        model_path=source_path_str,
        device=args.device,
        n_estimators=1,
        ignore_pretraining_limits=True,
    )
    estimator._initialize_model_variables()

    source_checkpoint = load_source_metadata(source_path)
    checkpoint = {
        "state_dict": estimator.model_.state_dict(),
        "config": asdict(estimator.configs_[0]),
        "architecture_name": source_checkpoint.get("architecture_name", "base"),
        "inference_config": source_checkpoint.get(
            "inference_config",
            asdict(estimator.inference_config_),
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)

    print(f"source_checkpoint: {source_path}")
    print(f"saved_checkpoint: {output_path.resolve()}")


if __name__ == "__main__":
    main()
