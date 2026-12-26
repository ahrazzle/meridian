"""Coalesce same-stream device memory across physical allocation boundaries.

Only free *mapped* bytes participate in best fit. When no contiguous
range fits, consider adjacent unbacked virtual pages and reclaim inactive
blocks elsewhere. Every address returned to the allocator is ordered by
one stream; wait on that stream only before changing physical mappings.
"""
from bisect import bisect_left, bisect_right, insort
import ctypes as ct
import math

from .driver import checked, cu, DeviceFull


class Region:
    def __init__(self, ordinal, stream):
        self.stream = stream
        self.prop = cu.AllocationProp(kind=cu.ALLOCATION_PINNED, location=cu.LOCATION_DEVICE, device=ordinal)
        self.access = cu.Access(cu.LOCATION_DEVICE, ordinal, cu.PROT_READWRITE)
        page = self.page = checked(cu.cuMemGetAllocationGranularity(ct.byref(self.prop), 0))
        # The largest number of chunks needed to back a full device and
        # the number of pages one partly used chunk can strand balance at sqrt.
        count = (checked(cu.cuMemGetInfo())[1] + page - 1) // page
        self.chunk = (1 + math.isqrt(count - 1)) * page
        self.size = count * page
        self.free, self.ends, self.slots, self.maps = {}, {}, [], []
        self.backed = self.peak = self.live = 0
        self.base = checked(cu.cuMemAddressReserve(self.size, page, 0, 0))

    def close(self):
        # The primary stream is already synchronized by the owner.
        for p, z in self.maps:
            checked(cu.cuMemUnmap(p, z - p))
        checked(cu.cuMemAddressFree(self.base, self.size))

    def owns(self, ptr):
        return self.base <= ptr < self.base + self.size

    def _put(self, p, z):
        if z > p:
            self.free[p] = z
            self.ends[z] = p
            insort(self.slots, (z - p, p))

    def _pop(self, p):
        z = self.free.pop(p)
        del self.ends[z]
        self.slots.pop(bisect_left(self.slots, (z - p, p)))
        return z

    def _join(self, p, z):
        if p in self.ends:
            p = self.ends[p]
            self._pop(p)
        if z in self.free:
            z = self._pop(z)
        self._put(p, z)

    def give(self, p, size):
        n = (size + 255) & -256
        self.live -= n
        self._join(p, p + n)

    def take(self, size):
        n = (size + 255) & -256
        i = bisect_left(self.slots, (n,))
        if i == len(self.slots):
            self._grow(n)
            i = bisect_left(self.slots, (n,))
        p = self.slots[i][1]
        self._put(p + n, self._pop(p))
        self.live += n
        return p

    def _map(self, p, size):
        handle = checked(cu.cuMemCreate(size, ct.byref(self.prop), 0))
        mapped = False
        try:
            try:
                checked(cu.cuMemMap(p, size, 0, handle, 0))
                mapped = True
            finally:
                checked(cu.cuMemRelease(handle))
            checked(cu.cuMemSetAccess(p, size, ct.byref(self.access), 1))
        except BaseException:
            if mapped:
                checked(cu.cuMemUnmap(p, size))
            raise
        insort(self.maps, (p, p + size))
        self._join(p, p + size)
        self.backed += size
        self.peak = max(self.peak, self.backed)

    def trim(self, need=None, lo=0, hi=0, *, synced=False):
        """Release whole idle blocks, protecting any pending allocation."""
        if need is not None and need <= 0:
            return
        left = sorted(self.free)
        for p, z in sorted(self.maps, key=lambda v: (v[1] - v[0], v[0]), reverse=True):
            if p < hi and z > lo:
                continue
            j = bisect_right(left, p) - 1
            if j < 0 or self.free[left[j]] < z:
                continue
            if not synced:
                checked(cu.cuStreamSynchronize(self.stream))
                synced = True
            checked(cu.cuMemUnmap(p, z - p))
            self.maps.remove((p, z))
            self.backed -= z - p
            a = left.pop(j)
            b = self._pop(a)
            self._put(a, p)
            self._put(z, b)
            left[j:j] = ([a] if a < p else []) + ([z] if z < b else [])
            if need is not None:
                need -= z - p
                if need <= 0:
                    return

    def _grow(self, n):
        page = self.page
        holes = []
        top = self.base
        for p, z in self.maps:
            if p > top:
                holes.append((top, p))
            top = z
        limit = self.base + self.size
        if top < limit:
            holes.append((top, limit))
        # Each maximal free address range consists of mapped free spans
        # and holes. Compare the pages needed at their left endpoints.
        start = stop = self.base
        best = None
        for a, b in sorted([*holes, *self.free.items()]) + [(limit + 1, limit + 1)]:
            if a != stop:
                if stop - start >= n:
                    end = ((start + n + page - 1) // page) * page
                    demand = [(p, min(z, end)) for p, z in holes if p < end and z > start]
                    score = sum(z - p for p, z in demand), stop - start, start, demand
                    if best is None or score < best:
                        best = score
                start = a
            stop = b
        if best is None:
            raise DeviceFull("No contiguous device address range")
        count, _, start, demand = best
        budget = max(self.peak, ((self.live + n + page - 1) // page) * page)
        self.trim(self.backed + count - budget, start, start + n)
        for a, b in demand:
            for p in range(a, b, self.chunk):
                self._map(p, min(b - p, self.chunk))
