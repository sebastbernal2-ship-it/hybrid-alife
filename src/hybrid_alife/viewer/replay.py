"""Replay container for the browser viewer (format ``HVR1``).

A replay is one gzip stream: ``b"HVR1"``, a little-endian uint32 header length, a UTF-8
JSON header padded with spaces to a 4-byte boundary, then raw little-endian arrays. The
header's ``arrays`` table gives each array's dtype, shape, byte offset (from the end of the
header, 4-byte aligned) and codec. Codec ``"delta-shuffle"`` (int16 only) stores
differences along axis 0 (wrapping) with all low bytes before all high bytes, which makes
smooth fields compress well. The reader in ``web/viewer.js`` mirrors :func:`read_replay`.
"""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"HVR1"
_DTYPES = ("uint8", "int16", "int32", "float32")


def _encode(array: np.ndarray, codec: str) -> bytes:
    little = array.astype(array.dtype.newbyteorder("<"))
    if codec == "raw":
        return little.tobytes()
    if codec != "delta-shuffle" or array.dtype != np.int16:
        raise ValueError(f"unsupported codec {codec!r} for {array.dtype}")
    delta = little.copy()
    delta[1:] = little[1:] - little[:-1]  # int16 arithmetic wraps; decoding wraps back
    return np.frombuffer(delta.tobytes(), np.uint8).reshape(-1, 2).T.tobytes()


def write_replay(path: str | Path, meta: dict, arrays: dict[str, tuple[np.ndarray, str]]) -> Path:
    """Write ``arrays`` (name -> (array, codec)) plus JSON-serialisable ``meta``."""
    table, blobs, offset = {}, [], 0
    for name, (array, codec) in arrays.items():
        array = np.ascontiguousarray(array)
        if array.dtype.name not in _DTYPES:
            raise ValueError(f"{name}: unsupported dtype {array.dtype}")
        blob = _encode(array, codec)
        table[name] = {"dtype": array.dtype.name, "shape": list(array.shape),
                       "offset": offset, "codec": codec}
        blob += b"\0" * (-len(blob) % 4)
        blobs.append(blob)
        offset += len(blob)
    header = json.dumps({"meta": meta, "arrays": table}, allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = MAGIC + struct.pack("<I", len(header)) + header + b"".join(blobs)
    path.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    return path


def read_replay(path: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    try:
        payload = gzip.decompress(Path(path).read_bytes())
        if len(payload) < 8 or payload[:4] != MAGIC:
            raise ValueError("not an HVR1 replay")
        size = struct.unpack_from("<I", payload, 4)[0]
        body = 8 + size
        if size == 0 or body > len(payload):
            raise ValueError("truncated HVR1 header")
        try:
            header = json.loads(payload[8:body])
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid HVR1 header: {exc}") from exc
        if not isinstance(header, dict) or not isinstance(header.get("meta"), dict):
            raise ValueError("invalid HVR1 header: expected meta and arrays")
        table = header.get("arrays")
        if not isinstance(table, dict):
            raise ValueError("invalid HVR1 header: arrays must be an object")
        arrays = {}
        for name, spec in table.items():
            if not isinstance(spec, dict):
                raise ValueError(f"{name}: invalid array specification")
            dtype_name, shape, offset, codec = (
                spec.get("dtype"), spec.get("shape"), spec.get("offset"), spec.get("codec")
            )
            if dtype_name not in _DTYPES:
                raise ValueError(f"{name}: unsupported dtype {dtype_name!r}")
            if codec not in ("raw", "delta-shuffle") or (
                codec == "delta-shuffle" and dtype_name != "int16"
            ):
                raise ValueError(f"{name}: unsupported codec {codec!r} for {dtype_name}")
            if (not isinstance(shape, list) or not shape
                    or any(type(dim) is not int or dim < 0 for dim in shape)):
                raise ValueError(f"{name}: invalid array shape")
            if type(offset) is not int or offset < 0 or offset % 4:
                raise ValueError(f"{name}: invalid array offset")
            dtype = np.dtype(dtype_name).newbyteorder("<")
            count = int(np.prod(shape, dtype=object))
            length = count * dtype.itemsize
            start = body + offset
            if start > len(payload) or length > len(payload) - start:
                raise ValueError(f"{name}: truncated array data")
            raw = np.frombuffer(payload, np.uint8, length, start)
            if codec == "delta-shuffle":
                if length % 2:
                    raise ValueError(f"{name}: invalid delta-shuffle byte length")
                interleaved = raw.reshape(2, -1).T.tobytes()
                delta = np.frombuffer(interleaved, dtype).reshape(shape)
                arrays[name] = np.cumsum(delta, axis=0, dtype=np.int16)
            else:
                arrays[name] = np.frombuffer(raw.tobytes(), dtype).reshape(shape)
        return header["meta"], arrays
    except ValueError:
        raise
    except (OSError, EOFError, gzip.BadGzipFile, json.JSONDecodeError, KeyError,
            TypeError, struct.error, OverflowError) as exc:
        raise ValueError(f"invalid HVR1 replay: {exc}") from exc
