"""Safe MessagePack serialization for NumPy values."""

from __future__ import annotations

import functools
import math

import msgpack
import numpy as np


_MAX_ARRAY_BYTES = 8 * 1024 * 1024
_UNSUPPORTED_DTYPE_KINDS = {"V", "O", "c"}


def _pack(value):
    if (
        isinstance(value, (np.ndarray, np.generic))
        and value.dtype.kind in _UNSUPPORTED_DTYPE_KINDS
    ):
        raise ValueError(f"Unsupported NumPy dtype: {value.dtype}")
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        return {
            b"__ndarray__": True,
            b"data": contiguous.tobytes(),
            b"dtype": contiguous.dtype.str,
            b"shape": contiguous.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    return value


def _get_marker(value, key):
    if key in value:
        return value[key]
    text_key = key.decode("ascii")
    if text_key in value:
        return value[text_key]
    return None


def _unpack(value):
    if _get_marker(value, b"__ndarray__"):
        dtype = np.dtype(_get_marker(value, b"dtype"))
        shape = tuple(int(size) for size in _get_marker(value, b"shape"))
        if dtype.kind in _UNSUPPORTED_DTYPE_KINDS:
            raise ValueError(f"Unsupported NumPy dtype: {dtype}")
        if len(shape) > 5 or any(size < 0 for size in shape):
            raise ValueError(f"Unsupported NumPy shape: {shape}")
        expected_bytes = math.prod(shape) * dtype.itemsize
        data = _get_marker(value, b"data")
        if isinstance(data, str):
            data = data.encode("latin1")
        if expected_bytes != len(data) or expected_bytes > _MAX_ARRAY_BYTES:
            raise ValueError("Invalid or oversized NumPy MessagePack payload")
        return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    if _get_marker(value, b"__npgeneric__"):
        dtype = np.dtype(_get_marker(value, b"dtype"))
        if dtype.kind in _UNSUPPORTED_DTYPE_KINDS:
            raise ValueError(f"Unsupported NumPy dtype: {dtype}")
        return dtype.type(_get_marker(value, b"data"))
    return value


Packer = functools.partial(msgpack.Packer, default=_pack, use_bin_type=True)
packb = functools.partial(msgpack.packb, default=_pack, use_bin_type=True)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack, raw=False)
