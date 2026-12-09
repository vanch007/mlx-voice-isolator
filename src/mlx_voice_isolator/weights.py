# Copyright 2026 Inworld AI / MLX port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""Direct .safetensors weight loader and PyTorch-to-MLX key mapper."""

import json
import mlx.core as mx

from mlx_voice_isolator import config as cfg_lib
from mlx_voice_isolator import model as modeling

_STATE_PREFIXES = ("_forward_module.", "module.", "model.", "isolator.")
_TRAINING_ONLY_PREFIXES = (
    "discriminator.",
    "disc.",
    "ema.",
    "optimizer.",
    "scheduler.",
    "enhance_decoder.",
    "decision_head.",
)


def _strip_prefixes(state: dict[str, mx.array]) -> dict[str, mx.array]:
    for p in _STATE_PREFIXES:
        if any(k.startswith(p) for k in state):
            state = {(k[len(p) :] if k.startswith(p) else k): v for k, v in state.items()}
    return state


def _map_key_to_mlx(key: str) -> str:
    """Maps PyTorch VoiceIsolatorNetwork state_dict keys onto MLX module attributes."""
    # encoders.{b}.0.{weight,bias} -> encoders.{b}.norm.{weight,bias}
    # encoders.{b}.1.{weight,bias} -> encoders.{b}.linear.{weight,bias}
    if key.startswith("encoders."):
        parts = key.split(".")
        idx_map = {"0": "norm", "1": "linear"}
        if parts[2] in idx_map:
            parts[2] = idx_map[parts[2]]
        return ".".join(parts)

    # denoise_decoder.heads.{b}.{0,1,3}.{weight,bias} -> .{norm,fc1,fc2}.{weight,bias}
    if key.startswith("denoise_decoder.heads."):
        parts = key.split(".")
        idx_map = {"0": "norm", "1": "fc1", "3": "fc2"}
        if parts[3] in idx_map:
            parts[3] = idx_map[parts[3]]
        return ".".join(parts)

    # blocks.{i}.time_transformer.ffn.{0,3}.{weight,bias} -> .ffn_{0,3}.{weight,bias}
    if ".time_transformer.ffn.0." in key:
        return key.replace(".time_transformer.ffn.0.", ".time_transformer.ffn_0.")
    if ".time_transformer.ffn.3." in key:
        return key.replace(".time_transformer.ffn.3.", ".time_transformer.ffn_3.")

    return key


def read_checkpoint(path: str) -> tuple[dict, dict[str, mx.array]]:
    """Reads safetensors metadata config and tensors directly via MLX."""
    if not path.endswith(".safetensors"):
        raise ValueError(f"{path}: pure-MLX loader expects a .safetensors checkpoint.")
    raw_weights, meta = mx.load(path, return_metadata=True)
    if "config" not in meta:
        raise ValueError(f"{path}: safetensors metadata lacks 'config' entry.")
    arch = json.loads(meta["config"])
    return arch, _strip_prefixes(raw_weights)


def load_model(path: str) -> modeling.VoiceIsolatorNetwork:
    """Builds and loads VoiceIsolatorNetwork from a safetensors checkpoint."""
    arch, state = read_checkpoint(path)
    config = cfg_lib.VoiceIsolatorConfig.from_dict(arch)
    model = modeling.VoiceIsolatorNetwork(config)

    # Expected leaf parameter keys from MLX tree
    from mlx.utils import tree_flatten

    expected_keys = {k for k, _ in tree_flatten(model.parameters()) if k != "window"}
    mapped: list[tuple[str, mx.array]] = []
    seen: set[str] = set()
    unexpected: list[str] = []

    for orig_k, tensor in state.items():
        if orig_k.startswith(_TRAINING_ONLY_PREFIXES):
            continue
        if orig_k in ("window", "denoise_decoder.controls", "lookahead_choices", "lookahead_index"):
            continue
        mlx_k = _map_key_to_mlx(orig_k)
        if mlx_k not in expected_keys:
            unexpected.append(orig_k)
        else:
            mapped.append((mlx_k, tensor))
            seen.add(mlx_k)

    missing = sorted(expected_keys - seen)
    if missing or unexpected:
        raise RuntimeError(
            f"{path}: checkpoint mismatch: {len(missing)} missing {missing[:4]}, "
            f"{len(unexpected)} unexpected {unexpected[:4]}."
        )

    model.load_weights(mapped, strict=True)
    model.invalidate_packed()
    mx.eval(model.parameters())
    return model
