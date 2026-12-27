"""One owned copy of the ordered rows, independent of the caller's input."""
from __future__ import annotations

import os
import threading
import numpy as np

from .buffer import HOST, state
from .driver import Event, cu, checked
from .linear import Matrix


class Reference(Matrix):
    """Present float32 rows to every reader, including a CPU fallback.

    The fit may already own either the ordered matrix on the fitting
    stream, or exact half-width inputs and their double affine map. A
    host read replaces that storage with a single ordinary NumPy buffer.
    No reference aliases the caller's input.
    """

    def __init__(self, rows, shift=None, scale=None):
        n, d = self.shape = rows.shape
        self.gpu, self.device = None, HOST
        self.dtype, self.strides = np.dtype(np.float32), (d, 1)
        self.offset, self._count = 0, n * d
        self._lock = threading.Lock()
        self._packed = self._pending = self._ready = None
        if shift is None:
            if not rows.is_cuda or not rows.is_contiguous() or rows.dtype != self.dtype:
                raise ValueError("Expected ordered, contiguous device rows")
            self._pending = rows
            ready = Event(rows.gpu)
            ready.record(rows.gpu.stream)
            self._ready = ready
        else:
            if rows.dtype != np.float16 or shift.dtype != np.float64 or shift.shape != (d,):
                raise ValueError("Expected raw half rows with a double shift")
            self._packed = rows, shift.copy(), scale

    # A view, a conversion or a copy is an ordinary matrix. Only the
    # original reference may be deferred.
    host = Matrix.host
    _bind = Matrix._bind

    @property
    def buffer(self):
        with self._lock:
            if self._packed is not None:
                from .._affine import _expand
                raw, shift, scale = self._packed
                self._array = _expand(raw, None, shift, scale)
                self._packed = None
            if self._pending is not None:
                x = self._pending
                dev = x.gpu
                if dev.pid != os.getpid():
                    raise RuntimeError("Use a spawned process, not fork(), after initializing CUDA")
                array = np.empty(self.shape, dtype=self.dtype)
                # The input is immutable. No operation here touches the
                # originating thread's stream, pool or scratch lists.
                checked(cu.cuCtxPushCurrent(dev.context))
                try:
                    if self._ready is not None:
                        self._ready.synchronize()
                        self._ready = None
                    checked(cu.cuMemcpyDtoH(array.ctypes.data, x.data_ptr(), array.nbytes))
                finally:
                    checked(cu.cuCtxPopCurrent())
                self._array = array
                self._pending = None
            return self._array

    def __reduce__(self):
        packed = self._packed
        return (Reference, packed) if packed is not None else (Matrix.host, (self.buffer,))


def unpack_into(x, destination):
    """Stream normalized rows to either a row- or column-major device matrix."""
    packed = x._packed if isinstance(x, Reference) else None
    if packed is None:
        return False
    from .._affine import AffineRows, _upload
    raw, shift, scale = packed
    d = destination.device
    shift = Matrix.host(shift).to(d)
    for a, tile in _upload(raw, d):
        rows = AffineRows(tile, shift, scale)
        destination[a:a+len(tile)].copy_(rows[:])
    return True


def resident(x, dev):
    """Borrow only for the internal, read-only map search."""
    rows = x._pending if isinstance(x, Reference) else None
    return rows if rows is not None and rows.gpu is state(dev) else None
