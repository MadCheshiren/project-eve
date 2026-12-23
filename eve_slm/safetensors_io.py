"""Safe `.safetensors` header & tensor loader with zero-pickle guarantees.

Uses `safetensors` when installed and falls back to a tiny pure-Python header +
`torch.frombuffer` loader so Eve-40M checkpoints and LoRA cartridges load cleanly
in minimal environments without pickle deserialization.
"""

from __future__ import annotations

import json
import struct
from typing import Any


def read_safetensors_header(path: str) -> tuple[dict[str, Any], dict[str, str], int]:
    """Reads only the UTF-8 JSON header of a `.safetensors` file (pure stdlib)."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    metadata = dict(header.pop("__metadata__", {}) or {})
    return header, metadata, 8 + header_len


def load_safetensors_state(path: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Loads tensors and `__metadata__` from a `.safetensors` file onto CPU."""
    import torch

    try:
        from safetensors import safe_open

        tensors: dict[str, torch.Tensor] = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            metadata = dict(f.metadata() or {})
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        return tensors, metadata
    except ImportError:
        pass

    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    header, metadata, data_start = read_safetensors_header(path)
    tensors = {}
    with open(path, "rb") as f:
        for key, info in header.items():
            st_dtype = info["dtype"]
            if st_dtype not in dtype_map:
                raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for {key}")
            s0, s1 = info["data_offsets"]
            f.seek(data_start + s0)
            buf = bytearray(f.read(s1 - s0))
            t = torch.frombuffer(buf, dtype=dtype_map[st_dtype]).clone()
            tensors[key] = t.view(*info["shape"])
    return tensors, metadata
