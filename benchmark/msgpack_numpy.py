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


def _unpack(value):
    if b"__ndarray__" in value:
        dtype = np.dtype(value[b"dtype"])
        shape = tuple(int(size) for size in value[b"shape"])
        if dtype.kind in _UNSUPPORTED_DTYPE_KINDS:
            raise ValueError(f"Unsupported NumPy dtype: {dtype}")
        if len(shape) > 5 or any(size < 0 for size in shape):
            raise ValueError(f"Unsupported NumPy shape: {shape}")
        expected_bytes = math.prod(shape) * dtype.itemsize
        data = value[b"data"]
        if expected_bytes != len(data) or expected_bytes > _MAX_ARRAY_BYTES:
            raise ValueError("Invalid or oversized NumPy MessagePack payload")
        return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    if b"__npgeneric__" in value:
        dtype = np.dtype(value[b"dtype"])
        if dtype.kind in _UNSUPPORTED_DTYPE_KINDS:
            raise ValueError(f"Unsupported NumPy dtype: {dtype}")
        return dtype.type(value[b"data"])
    return value


Packer = functools.partial(msgpack.Packer, default=_pack)
packb = functools.partial(msgpack.packb, default=_pack)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack)
