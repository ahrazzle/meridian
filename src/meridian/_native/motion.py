"""A stable table of proposals for the moving pieces of a planar map.

Three inclusive scans number all components, components allowed to move,
and rows in those components. Only these three counts cross the stream
before the trials. Sorting those rows by component *stably* preserves
both their ticket order and their original row identities. The positions
of components that stay put are never needed; their random draws are.
"""
from __future__ import annotations

import numpy as np

from .. import _arrays as xp
from .order import prefix_inplace, rank


_GROUPS = r"""
extern "C" __global__ void sizes(const int* parent, int* size, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned full = __ballot_sync(0xffffffffu, i < n);
    if (i >= n) return;
    int r = parent[i];
    #if __CUDA_ARCH__ >= 700
    unsigned same = __match_any_sync(full, r);
    if ((threadIdx.x & 31) == __ffs(same) - 1) atomicAdd(size + r, __popc(same));
    #else
    atomicAdd(size + r, 1);
    #endif
}
extern "C" __global__ void marks(const int* parent, const int* size, int* prefix,
                                 int n, float limit) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r = parent[i], s = size[r];
    bool free = s < n && s <= limit;
    prefix[i] = r == i;
    prefix[n + i] = free && r == i;
    prefix[2LL * n + i] = free;
}
extern "C" __global__ void pack(int* parent, const int* size, const int* prefix,
        const float* draws, int* key, int* src, long long* active, int* ends,
        unsigned char* bold, int n, float limit) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r = parent[i], s = size[r];
    if (s >= n || s > limit) { parent[i] = -1; return; }
    int p = prefix[(long long)n + r] - 1, j = prefix[2LL * n + i] - 1;
    key[j] = parent[i] = p;
    src[j] = i;
    if (r == i) {
        int ord = prefix[r] - 1;
        active[p] = ord;
        bold[p] = draws[ord] < 0.5f;
        ends[p + 1] = s;
    }
}
extern "C" __global__ void gather(const float2* y, const int* src, const long long* perm,
        const int* piece, const int* ends, float2* pos, long long* row, int* row32,
        long long* member, int* first, int* last, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    int i = src[perm[j]], p = piece[i];
    pos[j] = y[i];
    row[j] = row32[j] = i;
    member[j] = p;
    first[j] = ends[p];
    last[j] = ends[p+1];
}
// Read each eligible component in its original row order. The second
// moment uses centered differences, not a difference of large squares.
extern "C" __global__ void moments(const float2* x, const int* ends, float2* center,
        float* radius, float* share, int m, int k, float inv, float own, float rest) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= m) return;
    int a = ends[p], b = ends[p+1], s = b-a;
    float u = 0.f, v = 0.f;
    for (int i=a; i<b; ++i) { u += x[i].x; v += x[i].y; }
    u /= s; v /= s;
    center[p] = make_float2(u, v);
    float total = 0.f;
    for (int i=a; i<b; ++i) {
        float dx = x[i].x-u, dy = x[i].y-v;
        total += __fmul_rn(dx,dx) + __fmul_rn(dy,dy);
    }
    radius[p] = sqrtf(2.f * (total / s) + inv);
    if (share) share[p] = own + rest * s / (s + k);
}
extern "C" __global__ void select(const float* change, const unsigned char* has,
        const float* order, const float* share, const int* ends,
        int* which, int* moved, int n, int m, int offers, float strength, float gain) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= m) return;
    int a = ends[p], b = ends[p+1], winner = -1;
    float best = 0.f;
    for (int t = 0; t < offers; ++t) {
        if (!has[(long long)t*m + p]) continue;
        float total = 0.f;
        for (int j=a; j<b; ++j) {
            long long h = (long long)t*n+j;
            float v = change[h];
            if (order) v = fmaf(gain, __fmul_rn(share[p], __fmul_rn(order[h], strength)), v);
            total += v;
        }
        if (isnan(total)) { winner = -1; break; }
        if (total < best) { best = total; winner = t; }
    }
    which[p] = winner;
    if (winner >= 0) atomicAdd(moved, b-a);
}
extern "C" __global__ void apply(float2* y, float2* vel, const int* row,
        const long long* member, const float2* steps, const int* which, int n, int m) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    int p = member[r], t = which[p];
    if (t >= 0) {
        int i = row[r];
        float2 u = steps[(long long)t*m+p];
        y[i].x += u.x;
        y[i].y += u.y;
        vel[i] = make_float2(0.f, 0.f);
    }
}
"""


def plan(y, parent, limit, gen, count, k, own):
    """Number connected pieces by their least row. Reuse parent for the
    active piece index, with -1 for members of a fixed component.
    """
    gpu, n = y.gpu, len(y)
    size = parent.new_zeros(n)
    prefix = parent.new_empty((3, n))
    blocks = (n + 255) // 256
    gpu.launch(_GROUPS, "sizes", (parent, size, n), blocks)
    gpu.launch(_GROUPS, "marks", (parent, size, prefix, n, limit), blocks)
    prefix_inplace(gpu, prefix, np.int32, 3, n)
    total, m, r = prefix[:, -1].tolist()
    draws = xp.rand(total, device=y.device, generator=gen)
    if not r:
        return None
    active = parent.new_empty(m, dtype=xp.int64)
    bold = parent.new_empty(m, dtype=xp.bool)
    ends = parent.new_zeros(m+1)
    key, src = parent.new_empty(r), parent.new_empty(r)
    args = parent, size, prefix, draws, key, src, active, ends, bold, n, limit
    gpu.launch(_GROUPS, "pack", args, blocks)
    del size, prefix, draws, args
    prefix_inplace(gpu, ends, np.int32, 1, m+1)
    _, order = rank(gpu, key, np.uint32, 1, r, bits=(m-1).bit_length(), values=False)
    del key
    row, member = active.new_empty(r), active.new_empty(r)
    row32, first, last = parent.new_empty(r), parent.new_empty(r), parent.new_empty(r)
    pos, center, radius = y.new_empty((r,2)), y.new_empty((m,2)), y.new_empty(m)
    args = y, src, order, parent, ends, pos, row, row32, member, first, last, r
    gpu.launch(_GROUPS, "gather", args, (r+255)//256)
    share = None if own is None else y.new_empty(m)
    a = own or 0.0
    args = pos, ends, center, radius, share, m, k, 1.0/count, a, 1.0-a
    gpu.launch(_GROUPS, "moments", args, (m+255)//256)
    return row, row32, member, pos, first, last, ends, center, radius, share, active, bold, total


def apply(y, vel, row, member, ends, steps, has, change, order, share, strength, gain):
    gpu, n, (offers, m) = y.gpu, len(row), steps.shape[:2]
    winner, moved = row.new_empty(m), row.new_zeros(())
    args = change, has, order, share, ends, winner, moved, n, m, offers, strength, gain
    gpu.launch(_GROUPS, "select", args, (m+255)//256)
    gpu.launch(_GROUPS, "apply", (y, vel, row, member, steps, winner, n, m), (n+255)//256)
    return int(moved)
