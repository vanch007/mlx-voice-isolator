# Copyright 2026 Inworld AI / MLX port by Vanch Ye
# Licensed under the Apache License, Version 2.0
"""Named model registry: release names, Hub locations and SHA-256 checksums."""

import hashlib
import os

MODELS = {
    "voice-isolator-v1": {
        "repo_id": "inworld/voice-isolator",
        "filename": "denoiser.safetensors",
        "sha256": "647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53",
        "revision": "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
        "stage": 1,
        "description": "Voice Isolator v1 for recorded audio, 48 kHz: offline only.",
    },
    "voice-isolator-v1-realtime": {
        "repo_id": "inworld/voice-isolator",
        "filename": "denoiser_realtime.safetensors",
        "sha256": "76598f05523c0669e76562a8b2f31c9d395fca316e80c907ee11775e7497ae0f",
        "revision": "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
        "stage": 1,
        "description": "Voice Isolator v1 for live audio, 48 kHz: streaming only.",
    },
    "voice-isolator-v1.5": {
        "repo_id": "vanch007/inworld-voice-isolator-v1.5-mlx",
        "filename": "denoiser_v15.safetensors",
        "sha256": "1cd585365e4a1666c8ea6b016eaabf083bba4bf580ba97ef1f44965e0c890744",
        "revision": "main",
        "stage": 2,
        "description": "Voice Isolator v1.5 (131M: foreground/both mono + stereo 2-stem vocals), 48 kHz offline.",
    },
}

HF_SCHEME = "hf://"
REPO_ID = "inworld/voice-isolator"
MODE_MODELS = {
    "offline": "voice-isolator-v1",
    "streaming": "voice-isolator-v1-realtime",
}


def parse_hf(spec: str) -> tuple[str, str, str | None]:
    body = spec[len(HF_SCHEME) :]
    body, _, revision = body.partition("@")
    parts = body.split("/")
    if len(parts) < 3 or not all(parts):
        raise ValueError(f"'{spec}' must look like hf://<org>/<repo>/<file>[@<revision>].")
    return "/".join(parts[:2]), "/".join(parts[2:]), revision or None


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(name_or_path: str, mode: str = "offline") -> str:
    """Returns a local safetensors path for a released model, an hf:// spec, or a file path."""
    if name_or_path == REPO_ID:
        if mode not in MODE_MODELS:
            raise ValueError(f"mode must be one of {tuple(MODE_MODELS)}, got {mode!r}.")
        name_or_path = MODE_MODELS[mode]
    entry = MODELS.get(name_or_path)
    if entry is not None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=entry["repo_id"],
            filename=entry["filename"],
            revision=entry["revision"],
        )
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise RuntimeError(
                f"Checksum mismatch for {name_or_path}: expected {entry['sha256']}, got {digest}."
            )
        return path
    if name_or_path.startswith(HF_SCHEME):
        from huggingface_hub import hf_hub_download

        repo_id, filename, revision = parse_hf(name_or_path)
        return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
    if os.path.exists(name_or_path):
        return name_or_path
    raise ValueError(
        f"'{name_or_path}' is neither a local file, an hf:// spec, nor a known model ({REPO_ID}, {', '.join(sorted(MODELS))})."
    )
