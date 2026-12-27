"""Private recorded command lists. No external framework, compiler or device cache.

A block is one straight-line function of explicit buffers, typed scalar
slots and static arguments, writing its results to supplied destinations.
First call runs normally, recording only the kernels, copies and scratch
lifetimes. Later uses patch the launch addresses, not the estimator.
"""
from __future__ import annotations
import ctypes as ct
import weakref
from .driver import cu, checked, Allocation, DeviceFull, _Arguments
from .numeric import Grid, Ref
from .buffer import View, state


class _Tape:
    def __init__(self, dev, args, dyn, *, fixed=False):
        self.fixed = fixed
        self.dev = dev
        self.stream = dev.stream
        self.commands = []
        self.valid = True
        self.temps = {}
        self.free = {}
        self.size = 0
        self.floats = tuple(map(ct.c_float, dyn))
        self.patches = [[] for _ in range(len(args) + 1)]
        self.inputs = []
        for i, arg in enumerate(args):
            if arg is not None:
                a = arg.buffer if isinstance(arg, View) else arg
                self.inputs.append((a.ptr, a.ptr + a.size, i, arg.data_ptr()))

    def host_access(self):
        self.valid = False

    def retire(self, ptr, width, offset):
        self.temps.pop(ptr)
        self.free[width].append(offset)

    def allocate(self, n):
        a = Allocation(self.dev, n)
        if n:
            width = (n + 255) & -256
            idle = self.free.setdefault(width, [])
            if idle:
                offset = idle.pop()
            else:
                offset, self.size = self.size, self.size + width
            self.temps[a.ptr] = (n, offset)
            weakref.finalize(a, self.retire, a.ptr, width, offset)
        return a

    def bind(self, ptr, target, index):
        if not ptr:
            return
        for base, end, i, start in self.inputs:
            if base <= ptr < end:
                self.patches[i].append((target, index, ptr - start))
                return
        for base, (n, offset) in self.temps.items():
            if base <= ptr < base + n:
                self.patches[-1].append((target, index, offset + ptr - base))
                return
        # In a fixed graph the caller owns all non-temporary operands
        # through the last replay. Only its short-lived scratch moves.
        if not self.fixed:
            self.valid = False

    def kernel(self, entry, grid, block, shared, args):
        if not self.valid:
            return
        if self.fixed:
            # Patching a temporary embedded in a strided descriptor must
            # not overwrite the argument supplied by the caller.
            args = tuple(type(x).from_buffer_copy(x) if isinstance(x, (Ref, Grid, ct.c_void_p,
                         ct.c_int, ct.c_longlong, ct.c_double, ct.c_float)) else x for x in args)
        t = _Arguments(len(args))
        table = t.pack(self.dev, args)
        refs = []
        for i, a in enumerate(args):
            if hasattr(a, "data_ptr"):
                self.bind(a.data_ptr(), t.words, i)
            elif isinstance(a, (Ref, ct.c_void_p)):
                refs.append(a)
                self.bind(a.ptr if isinstance(a, Ref) else a.value, (ct.c_uint64 * 1).from_buffer(a), 0)
            elif t.address[i] != t.base + 8 * i:
                if not isinstance(a, (Grid, ct.c_int, ct.c_longlong, ct.c_double, ct.c_float)):
                    self.valid = False
                refs.append(a)
        launch = entry, *grid, *block, shared, self.stream.handle, table, 0
        self.commands.append((cu.lib.cuLaunchKernel, launch, (t, refs)))

    def vendor(self, invoke, fn, plan, addresses, extras):
        """Record a checked call on a retained plan with relocatable operands."""
        slots = [ct.c_void_p(p) for p in addresses]
        for p, slot in zip(addresses, slots):
            self.bind(p, (ct.c_uint64 * 1).from_buffer(slot), 0)
        self.commands.append((invoke, (fn, plan, *slots, *extras), None))

    def memory(self, dst, src, size):
        a = ct.c_uint64(dst)
        self.bind(dst, (ct.c_uint64 * 1).from_buffer(a), 0)
        if src:
            b = ct.c_uint64(src)
            self.bind(src, (ct.c_uint64 * 1).from_buffer(b), 0)
            call = cu.lib.cuMemcpyDtoDAsync_v2
        else:
            b = 0
            call = cu.lib.cuMemsetD8Async
        self.commands.append((call, (a, b, size, self.stream.handle), None))

    def close(self):
        self.inputs.clear()
        if self.temps:
            # An escaped result may still be returned to this planner.
            # Its finalizer owns the ledger until the last release.
            return False
        self.free.clear()
        return self.valid and self.dev.stream is self.stream

    def replay(self, args, dyn):
        try:
            scratch = self.dev.allocate(self.size)
        except DeviceFull:
            return False
        self.issue(scratch, args, dyn)
        return True

    def issue(self, scratch, args=(), dyn=()):
        for slot, value in zip(self.floats, dyn):
            slot.value = value
        for obj, slots in zip((*args, scratch), self.patches):
            if slots:
                ptr = obj.data_ptr()
                for storage, i, offset in slots:
                    storage[i] = ptr + offset
        for call, operands, keep in self.commands:
            status = call(*operands)
            if status:
                checked((status,))


def _layout(a):
    if a is None:
        return None
    if isinstance(a, View):
        return type(a), a.shape, a.dtype, a.strides, a.offset % 256
    return type(a), a.size


def emit(fn, args, dyn=(), static=()):
    """Replay a stateless shape-dependent sequence. Scalar slots are float32."""
    dev = state()
    def default():
        fn(*args, *map(ct.c_float, dyn), *static)

    if dev.planner is not None:
        return default()
    if any((x.gpu if isinstance(x, View) else x.state) is not dev for x in args if x is not None):
        raise ValueError('Device mismatch')
    blocks = [(x.buffer if isinstance(x, View) else x).ptr for x in args if x is not None]
    if len(blocks) != len(set(blocks)):
        return default()
    key = fn, dev.stream, tuple(map(_layout, args)), len(dyn), static
    if key in dev.scratch:
        rec = dev.scratch[key]
        if rec is None or not rec.replay(args, dyn):
            return default()
        return
    rec = _Tape(dev, args, dyn)
    dev.recorder = dev.planner = rec
    try:
        fn(*args, *rec.floats, *static)
    finally:
        dev.planner = dev.recorder = None
    dev.scratch[key] = rec if rec.close() else None
