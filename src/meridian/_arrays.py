"""Array implementation for the current public operation.

Device arrays are local to one context. The framework path still supports
CPU input, precomputed graphs, legacy models and higher-dimensional maps.
Selecting an array implementation never changes an objective or schedule.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import sys
import threading
import weakref


_active = contextvars.ContextVar("array_scope", default=None)


def native():
    return _active.get() is not None


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    module = _active.get()
    if module is None:
        import torch as module
    return getattr(module, name)


@contextlib.contextmanager
def no_grad():
    if native():
        yield
    else:
        import torch

        with torch.no_grad():
            yield


def cached(cache):
    if not native():
        return cache
    dev = _active.get().state()
    return dev.scratch.setdefault(id(cache), {})


def randperm_prefix(n, limit, generator):
    if native():
        return _active.get().randperm(n, generator=generator, prefix=limit)
    import torch

    return torch.randperm(n, generator=generator)[:limit]


SEARCH_WIDTH = 256  # one column per thread of the search block


def _eligible(model):
    return (
        sys.platform == "linux"
        and str(model.device_str).split(":")[0] in ("auto", "cuda")
        and model.n_components == 2
        and model.metric != "precomputed"
        and not model.core
        and model.compression == 0.0
        and 4 * model.n_neighbors <= SEARCH_WIDTH
    )


def _device(model):
    if not _eligible(model):
        return None
    try:
        from ._native.runtime import device
    except ImportError:
        return None
    dev = device(model.device_str)
    # The fused byte screen uses the Ampere asynchronous copy and signed
    # byte matrix product. Older cards keep the tensor implementation.
    if dev is None or dev.cc[0] < 8:
        return None
    if "nvrtc" not in dev.paths:
        from ._native.kernels import installed, units
        req = set(units())
        if len(installed(dev.arch, req)) < len(req):
            return None
    return dev


def _convert(model):
    """Expose native host buffers to a CPU or incremental legacy caller."""
    import torch
    from ._native.buffer import View

    def convert(item):
        if isinstance(item, View):
            return torch.from_numpy(item.numpy())
        if isinstance(item, dict):
            return {key: convert(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return type(item)(map(convert, item))
        return item

    model._dev_cache = None
    model.__dict__.update({k: convert(v) for k, v in model.__dict__.items()})
    model._native_fit = False


def _borrow_query(model, method, args, kwargs, *, cpu=False):
    """Read the native reference through zero-copy tensor views.

    A query on another device must not change the representation of the
    fitted model or the next saved checkpoint. Only keep the device cache.
    """
    from copy import copy

    reader = copy(model)
    _convert(reader)
    if cpu:
        reader.device_str = "cpu"
    cache = model._dev_cache
    model._dev_cache = None
    if cache is not None and "owner" not in cache:
        reader._dev_cache = cache
    del cache
    result = method(reader, *args, **kwargs)
    model._dev_cache = reader._dev_cache
    return result


class HostQuery(Exception):
    """A fallback needs the CPU array implementation."""


def require_backend(device):
    if native() and device.type == "cpu":
        raise HostQuery


# A model has exactly one device reference cache. Only the owning stream
# may use it, until a new caller replaces it. Do not serialize independent
# models or make a synchronization object part of the model or checkpoint.
_leases = weakref.WeakValueDictionary()
_guard = threading.Lock()


def _lease(model):
    with _guard:
        key = id(model)
        lock = _leases.get(key)
        if lock is None:
            lock = threading.RLock()
            _leases[key] = lock
        return lock


def entry(method):
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        if native():
            return method(self, *args, **kwargs)
        with _lease(self):
            return invoke(self, *args, **kwargs)

    def invoke(self, *args, **kwargs):
        fit = method.__name__ == "fit"
        fitted = getattr(self, "_native_fit", False)
        query = method.__name__ == "transform_with_diagnostics"
        dev = _device(self) if fit or fitted else None
        if dev is None:
            if fitted and query:
                return _borrow_query(self, method, args, kwargs)
            if fitted:
                _convert(self)
            return method(self, *args, **kwargs)

        from ._native import api, runtime

        # Appending replaces whole arrays, one chunk at a time. If the
        # planner changes device on a later chunk, restart from the input
        # state, not an atlas which already includes some of the new rows.
        previous = vars(self).copy() if method.__name__ == "partial_fit" else None
        token = _active.set(api)
        if fit:
            self._dev_cache = None
        elif self._dev_cache is not None and self._dev_cache.get("owner") is not dev:
            self._dev_cache = None
        try:
            with runtime.execute(dev):
                result = method(self, *args, **kwargs)
                if fit:
                    self._native_fit = True
                elif self._dev_cache is not None:
                    self._dev_cache["owner"] = dev
                return result
        except HostQuery:
            if previous is not None:
                vars(self).clear()
                vars(self).update(previous)
        finally:
            _active.reset(token)
        if query:
            return _borrow_query(self, method, args, kwargs, cpu=True)
        _convert(self)
        spec, self.device_str = self.device_str, "cpu"
        try:
            return method(self, *args, **kwargs)
        finally:
            self.device_str = spec

    return call


def allocation_error(error):
    # Both the driver's allocator and an already loaded tensor consumer
    # (for instance a caller's callback) can exhaust the same GPU.
    current = _active.get()
    if current is not None and isinstance(error, current.cuda.OutOfMemoryError):
        return True
    module = sys.modules.get("torch")
    return module is not None and isinstance(error, module.cuda.OutOfMemoryError)


def run_starts(x):
    """Last nonzero position in a vector of run boundaries."""
    if not native():
        import torch

        return torch.cummax(x, dim=0).values
    if x.ndim != 1 or x.dtype != _active.get().int64:
        raise TypeError("Expected an int64 vector of run offsets")
    if not x.is_cuda:
        import numpy as np

        return x.host(np.maximum.accumulate(x.buffer))
    from ._native.order import prefix_inplace

    y = x.clone()
    prefix_inplace(x.gpu, y, x.dtype, 1, len(x), starts=True)
    return y


def legacy_caller(method):
    """Private state APIs can also be called with tensor devices by extensions."""

    @functools.wraps(method)
    def call(self, *args, **kw):
        if native():
            return method(self, *args, **kw)
        with _lease(self):
            if getattr(self, "_native_fit", False):
                _convert(self)
            return method(self, *args, **kw)

    return call
