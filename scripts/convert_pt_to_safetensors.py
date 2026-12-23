"""Zero-dependency bit-exact converter from Eve-40M `.pt` archives to `.safetensors`.

Reads PyTorch zip checkpoints (`data.pkl` + `data/<storage_key>`) without executing
arbitrary pickle callables or requiring PyTorch, writes official Hugging Face
`.safetensors` files with JSON metadata in `__metadata__`, and verifies SHA-256
byte-for-byte parity on every tensor.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pickle
import struct
import zipfile
from collections import OrderedDict


STORAGE_TO_SAFETENSORS = {
    "BFloat16Storage": ("BF16", 2),
    "HalfStorage": ("F16", 2),
    "FloatStorage": ("F32", 4),
    "DoubleStorage": ("F64", 8),
    "LongStorage": ("I64", 8),
    "IntStorage": ("I32", 4),
    "ShortStorage": ("I16", 2),
    "ByteStorage": ("U8", 1),
    "CharStorage": ("I8", 1),
    "BoolStorage": ("BOOL", 1),
}


class _StorageRef:
    def __init__(self, dtype_name: str, key: str, device: str, numel: int):
        self.dtype_name = dtype_name
        self.key = str(key)
        self.device = device
        self.numel = int(numel)


class _TensorRef:
    def __init__(self, storage: _StorageRef, offset: int, size: tuple[int, ...], stride: tuple[int, ...]):
        self.storage = storage
        self.offset = int(offset)
        self.size = tuple(int(s) for s in size)
        self.stride = tuple(int(s) for s in stride)


class _StorageType:
    def __init__(self, name: str):
        self.name = name


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
    return _TensorRef(storage, storage_offset, size, stride)


class _RestrictedTorchUnpickler(pickle.Unpickler):
    """Allowlists only PyTorch tensor/storage reconstruction primitives."""

    def find_class(self, module: str, name: str):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch" and name in STORAGE_TO_SAFETENSORS:
            return _StorageType(name)
        raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")

    def persistent_load(self, pid):
        tag, storage_type, key, device, numel = pid
        if tag != "storage":
            raise pickle.UnpicklingError(f"Unsupported persistent_load tag: {tag}")
        return _StorageRef(storage_type.name, key, str(device), int(numel))


def _is_contiguous(size: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    expected = 1
    for dim, st in zip(reversed(size), reversed(stride)):
        if dim != 1 and st != expected:
            return False
        expected *= dim
    return True


def convert_pt_to_safetensors(pt_path: str, st_path: str, kind: str) -> dict:
    """Converts a PyTorch `.pt` Eve checkpoint or LoRA cartridge to `.safetensors`."""
    with zipfile.ZipFile(pt_path, "r") as zf:
        pkl_names = [n for n in zf.namelist() if n.endswith("data.pkl")]
        if len(pkl_names) != 1:
            raise ValueError(f"Expected 1 data.pkl in {pt_path}, found {pkl_names}")
        prefix = pkl_names[0][: -len("data.pkl")]
        payload = _RestrictedTorchUnpickler(io.BytesIO(zf.read(pkl_names[0]))).load()

        if kind == "model":
            tensor_dict = payload["model"]
            metadata = {
                "format": "eve_slm_v1",
                "artifact": "base_checkpoint",
                "cfg_json": json.dumps(payload["cfg"], sort_keys=True),
            }
        elif kind == "lora":
            tensor_dict = payload["weights"]
            metadata = {
                "format": "eve_slm_lora_v1",
                "artifact": "gqa_lora",
                "name": str(payload["name"]),
                "meta_json": json.dumps(payload["meta"], sort_keys=True),
            }
        else:
            raise ValueError(f"Unknown kind: {kind}")

        header: dict[str, object] = {"__metadata__": metadata}
        chunks: list[bytes] = []
        src_hashes: dict[str, str] = {}
        cursor = 0

        for name in sorted(tensor_dict.keys()):
            t = tensor_dict[name]
            if not isinstance(t, _TensorRef):
                raise TypeError(f"Entry {name} is not a tensor: {type(t)}")
            if not _is_contiguous(t.size, t.stride):
                raise ValueError(f"Non-contiguous tensor {name}: size={t.size}, stride={t.stride}")
            st_dtype, elem_bytes = STORAGE_TO_SAFETENSORS[t.storage.dtype_name]
            numel = math.prod(t.size) if t.size else 1
            raw_storage = zf.read(f"{prefix}data/{t.storage.key}")
            start_b = t.offset * elem_bytes
            end_b = start_b + numel * elem_bytes
            if end_b > len(raw_storage):
                raise ValueError(f"Tensor {name} slice [{start_b}:{end_b}] exceeds storage {len(raw_storage)}")
            raw_bytes = raw_storage[start_b:end_b]

            header[name] = {
                "dtype": st_dtype,
                "shape": list(t.size),
                "data_offsets": [cursor, cursor + len(raw_bytes)],
            }
            src_hashes[name] = hashlib.sha256(raw_bytes).hexdigest()
            chunks.append(raw_bytes)
            cursor += len(raw_bytes)

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    # Pad header to 8-byte alignment per safetensors spec recommendation
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    os.makedirs(os.path.dirname(os.path.abspath(st_path)), exist_ok=True)
    with open(st_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)

    # Read back and verify 100% SHA-256 bit-exact match for every tensor
    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        parsed_header = json.loads(f.read(hlen).decode("utf-8"))
        data_start = 8 + hlen
        verified = 0
        for name, expected_hash in src_hashes.items():
            info = parsed_header[name]
            s0, s1 = info["data_offsets"]
            f.seek(data_start + s0)
            got = f.read(s1 - s0)
            got_hash = hashlib.sha256(got).hexdigest()
            if got_hash != expected_hash:
                raise AssertionError(f"SHA-256 mismatch on {name}: {got_hash} != {expected_hash}")
            verified += 1

    return {
        "src": pt_path,
        "dst": st_path,
        "tensors": verified,
        "src_bytes": os.path.getsize(pt_path),
        "dst_bytes": os.path.getsize(st_path),
        "metadata_keys": sorted(parsed_header["__metadata__"].keys()),
    }


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    jobs = [
        ("weights/eve40m_chat_sft.pt", "weights/eve40m_chat_sft.safetensors", "model"),
        ("weights/loras/cachalot_extractor.pt", "weights/loras/cachalot_extractor.safetensors", "lora"),
        ("weights/loras/cachalot_reader.pt", "weights/loras/cachalot_reader.safetensors", "lora"),
        ("weights/loras/strict_json_extractor.pt", "weights/loras/strict_json_extractor.safetensors", "lora"),
    ]
    for src_rel, dst_rel, kind in jobs:
        src = os.path.join(root, src_rel)
        dst = os.path.join(root, dst_rel)
        if not os.path.exists(src):
            print(f"[SKIP] Missing {src}")
            continue
        res = convert_pt_to_safetensors(src, dst, kind)
        print(
            f"[OK] {dst_rel}: {res['tensors']} tensors verified bit-exact (SHA-256) | "
            f"{res['src_bytes']:,} B -> {res['dst_bytes']:,} B"
        )


if __name__ == "__main__":
    main()
