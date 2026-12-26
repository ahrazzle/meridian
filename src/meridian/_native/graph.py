"""Replay one unchanged steady step on a private stream.

The warm step is a real iteration. Stream capture records but does not
execute the next step. No allocations or host-visible decisions may be
replayed; memory for every temporary is reserved before capture starts.
"""

from __future__ import annotations

import contextlib
import weakref

from .driver import Allocation, DeviceFull, checked, cu
from .buffer import state


class _NotStatic(Exception):
    pass


class _Slice:
    def __init__(self, arena, offset, size):
        self.arena = arena
        self.state = arena.state
        self.size = size
        self.ptr = arena.ptr + offset if size else 0

    def data_ptr(self):
        return self.ptr


class _Plan:
    """Track simultaneous allocations per size, by the lifetime of the storage."""

    def __init__(self, dev):
        self.dev = dev
        self.arena = None
        self.size = 0
        self.slots = {}
        self.live = 0
        self.static = True

    def host_access(self):
        self.static = False
        if self.arena is not None:
            raise _NotStatic

    def release(self, width, offset):
        self.slots[width].append(offset)
        self.live -= 1

    def allocate(self, size):
        if not 0 <= size < 1 << 63:
            raise ValueError("Invalid allocation extent")
        # All driver pointers are naturally aligned at 256 bytes.
        width = (size + 255) & -256
        pool = self.slots.setdefault(width, [])
        if pool:
            offset = pool.pop()
        elif self.arena is None:
            offset = self.size
            self.size += width
        else:
            raise _NotStatic
        block = Allocation(self.dev, size) if self.arena is None else _Slice(self.arena, offset, size)
        weakref.finalize(block, self.release, width, offset)
        self.live += 1
        return block

    @contextlib.contextmanager
    def track(self):
        if self.dev.planner is not None:
            raise RuntimeError("Nested capture")
        self.dev.planner = self
        try:
            yield
        finally:
            self.dev.planner = None


class _Replay:
    def __init__(self, dev, scratch, handle):
        self.scratch = scratch
        self.handle = handle
        self.stream = dev.stream
        self.end = weakref.finalize(self, dev.dispose, cu.cuGraphExecDestroy, handle)

    def reset(self):
        self.end()
        # Releases are enqueued on the same stream after the last launch.
        self.scratch = None

    def replay(self):
        if not self.end.alive or self.stream is not state().stream:
            raise RuntimeError("Captured graph belongs to another stream")
        checked(cu.cuGraphLaunch(self.handle, self.stream.handle))


def steady(step, refresh_box):
    """Perform exactly one real step. Return a replay or None."""
    dev = state()
    plan = _Plan(dev)
    with plan.track():
        step(refresh_box=refresh_box)
    if not plan.static or plan.live:
        return None
    try:
        plan.arena = dev.allocate(plan.size)
    except DeviceFull:
        return None
    stream = dev.stream.handle
    dev.drain()
    graph = 0
    try:
        checked(cu.cuStreamBeginCapture(stream, cu.THREAD_LOCAL))
        try:
            with plan.track():
                step(refresh_box=refresh_box)
        finally:
            graph = checked(cu.cuStreamEndCapture(stream))
        if plan.live:
            raise RuntimeError("Unreleased storage in a steady step")
        handle = checked(cu.cuGraphInstantiate(graph, 0))
        return _Replay(dev, plan.arena, handle)
    except (_NotStatic, DeviceFull):
        return None
    finally:
        if graph:
            checked(cu.cuGraphDestroy(graph))


class Refresh:
    """Reuse only a mesh refresh, not a step with changing ramp or momentum.

    The mesh calculation already writes into a caller-owned buffer in
    its cache. Record only once it has the right size and allocation;
    discard the graph when the grid size or any input pointer changes.
    """

    def __init__(self):
        self.key = None
        self.graph = None

    def clear(self):
        if self.graph is not None:
            self.graph.reset()
        self.graph = None
        self.key = None

    def __call__(self, field, y, side, cache, mass, core):
        key = (side, y.data_ptr(), None if mass is None else mass.data_ptr(), core)
        if self.key != key:
            self.clear()
        elif self.graph is not None:
            self.graph.replay()
            return cache["_grad_rep"]

        def run(refresh_box=True):
            nonlocal result
            result, _ = field(
                y,
                grid_size=side,
                beta_rep=1.0,
                mass_pt=mass,
                core=core,
                box_cache=cache,
                refresh_box=refresh_box,
                exact_small=True,
            )

        result = None
        if self.key is None and cache.get("G") == side and "_grad_rep" in cache and "_ker_fft" in cache:
            self.key = key
            self.graph = steady(run, refresh_box=True)
            if self.graph is not None and result is not cache["_grad_rep"]:
                self.clear()
        else:
            run()
        return result


class Pages:
    """Replay a fixed-size gather, update and scatter on changing indices.

    ``apply`` uses immutable settings and fixed buffers. Only the indices
    change between pages. Check every index on device and propagate any
    error at page completion, rather than interrupt capture between reads.
    """

    def __init__(self, apply, size):
        self.apply = apply
        self.size = size
        self.started = False
        self.graph = None

    def __call__(self, indices):
        if len(indices) != self.size or (self.started and self.graph is None):
            return self.apply(indices)
        if self.graph is not None:
            self.indices.copy_(indices)
            self.graph.replay()
        else:
            import numpy as np
            self.started = True
            try:
                self.indices = indices.clone()
                self.error = indices.new_zeros((), dtype=np.int32)
            except DeviceFull:
                return self.apply(indices)
            dev = indices.gpu
            dev.index_error = self.error
            try:
                self.graph = steady(lambda refresh_box: self.apply(self.indices), False)
            finally:
                dev.index_error = None
        if int(self.error):
            raise IndexError("Index out of range")
