"""Direct Cauchy operator for a full planar solve.

When exact pairs are cheaper than the smallest Fourier plane, traverse
all sources. Store only row potentials, counts and the two force columns.
A trial is an exact difference against the complement of its moving
piece: a common translation does not change any pair within the piece.
"""
from __future__ import annotations

from .. import _arrays as xp


_TILE = 2  # destination registers per warp
_SRC = r"""
extern "C" __global__ void rescale(float* charge, const double* z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) charge[i] *= (float)(z[0] / z[1]);
}
extern "C" __global__ void remember(double* z, const double* total, int fresh) {
    if (threadIdx.x) return;
    z[0] = fresh ? *total : z[1];
    z[1] = *total;
}
// A warp owns R destinations. All lanes read the same contiguous strip
// of sources and visit each exactly once; no atomic endpoint updates.
extern "C" __global__ void pairs(const float2* y, const float* charge,
        float* pot, float* held, float2* grad, int n, const float* width2, int level) {
    constexpr int R = PAIR_TILE;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * R, lane = threadIdx.x % 32;
    if (row >= n) return;
    float2 a[R];
    float c[R], x[R] = {}, b[R] = {}, p[R] = {}, h[R] = {};
    float w = width2 ? width2[level] : 1.f;
    #pragma unroll
    for (int r = 0; r < R; r++) {
        int i = min(row + r, n - 1);
        a[r] = y[i];
        c[r] = charge ? charge[i] : 1.f;
    }
    #pragma unroll 4
    for (int j = lane; j < n; j += 32) {
        float2 v = y[j];
        float z = charge ? charge[j] : 0.f;
        #pragma unroll
        for (int r = 0; r < R; r++) {
            float dx = a[r].x - v.x, dy = a[r].y - v.y;
            float q = j == row + r ? 0.f : w / (w + dx * dx + dy * dy);
            float q2 = q * q, force = q2 * (c[r] + z);
            p[r] += q;
            h[r] += q2;
            x[r] += dx * force;
            b[r] += dy * force;
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int d = 16; d; d /= 2) {
            x[r] += __shfl_down_sync(0xffffffffu, x[r], d);
            b[r] += __shfl_down_sync(0xffffffffu, b[r], d);
            p[r] += __shfl_down_sync(0xffffffffu, p[r], d);
            if (held) h[r] += __shfl_down_sync(0xffffffffu, h[r], d);
        }
        int i = row + r;
        if (!lane && i < n) {
            pot[i] = p[r];
            if (held) held[i] = h[r];
            float f = charge ? -2.f / n : -2.f / w;
            grad[i] = make_float2(f * x[r], f * b[r]);
        }
    }
}
extern "C" __global__ void add_scale(float2* dest, const float2* g, const double* z,
        const float* weights, int n, int level) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float c = (float)(2.0 * weights[level] / *z);
        dest[i].x += c * g[i].x;
        dest[i].y += c * g[i].y;
    }
}
extern "C" __global__ void trials(const float2* y, const float* charge,
        const long long* row, const int* piece, const float2* steps, const double* z,
        float* change, int n, int moving, int offers, int pieces, float width2, float weight) {
    int item = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (item >= moving * offers) return;
    int i = row[item % moving], group = piece[i];
    float2 a = y[i], shift = steps[(item / moving) * pieces + group];
    float2 b = make_float2(a.x + shift.x, a.y + shift.y);
    if (a.x == b.x && a.y == b.y) return;
    float c = charge ? charge[i] : 1.f, diff = 0.f;
    #pragma unroll 4
    for (int j = lane; j < n; j += 32) {
        float2 v = y[j];
        float ux = a.x - v.x, uy = a.y - v.y, vx = b.x - v.x, vy = b.y - v.y;
        float before = width2 / (width2 + ux * ux + uy * uy);
        float after = width2 / (width2 + vx * vx + vy * vy);
        float factor = charge ? c + charge[j] : 1.f;
        if (piece[j] != group) diff += factor * (after - before);
    }
    #pragma unroll
    for (int d = 16; d; d /= 2) diff += __shfl_down_sync(0xffffffffu, diff, d);
    if (!lane) change[item] += weight * (charge ? 0.5f : (float)(n / *z)) * diff;
}
""".replace("PAIR_TILE", str(_TILE))


def rescale(charge, z):
    charge.gpu.launch(_SRC, "rescale", (charge, z, len(charge)), (len(charge)+255)//256, fast=True)


def remember(field, z, total, renew):
    z.gpu.launch(_SRC, "remember", (z, total, int(renew)), 1, fast=True)
    if renew:
        field.charge.copy_(field.normaliser(field.pot))


class Direct:
    def __init__(self, n, dev, normaliser):
        self.N, self.dev, self.normaliser = n, dev, normaliser
        self.pot = xp.empty(n, device=dev)
        self.grad = xp.empty((n, 2), device=dev)
        self.held = xp.empty_like(self.pot)
        self.charge = self.points = None
        self.z = xp.ones(2, device=dev, dtype=xp.float64)

    def _run(self, key, args, blocks=None):
        self.pot.gpu.launch(_SRC, key, args, (self.N + 255) // 256 if blocks is None else blocks, fast=True)

    def _pairs(self, y, charge=None, held=None, widths=None, level=0):
        args = y, charge, self.pot, held, self.grad, self.N, widths, level
        block = 8 * _TILE
        self._run("pairs", args, (self.N + block - 1) // block)
        return self.pot.sum(dtype=xp.float64).clamp_min_(1e-300).reshape(1)

    def __call__(self, y, count=False, renew=False):
        if self.charge is None:
            total0 = self._pairs(y)
            self.charge = self.normaliser(self.pot)
            self._run("remember", (self.z, total0, 1), 1)
        rescale(self.charge, self.z)
        total = self._pairs(y, self.charge, self.held if count else None)
        remember(self, self.z, total, renew)
        return self.grad, total

    def broad(self, y, dest, weights, widths, first):
        for level in range(first, len(weights)):
            total = self._pairs(y, widths=widths, level=level)
            self._run("add_scale", (dest, self.grad, total, weights, self.N, level))

    def combine(self, y, scales, dest):
        weights = y.new_tensor([w for w, _ in scales])
        widths = y.new_tensor([s * s for _, s in scales])
        first = sum(w == 0.0 for w, _ in scales)
        self.broad(y, dest, weights, widths, first)

    def prepare(self, y, *, normalised):
        self(y)
        self.points = y

    def release(self):
        self.points = None

    def _change(self, y, row, steps, member, scale2, weight, dest, charge=None, total=None):
        piece = xp.full((self.N,), -1, device=y.device, dtype=xp.int32)
        piece[row] = member.int()
        offers, count = steps.shape[:2]
        args = y, charge, row, piece, steps, total, dest
        self._run("trials", (*args, self.N, len(row), offers, count, scale2, weight),
                  (offers * len(row) + 7) // 8)

    def add_cost(self, points, row, steps, member, first, last, width, weight, change):
        self._change(self.points, row, steps, member, width * width, weight, change, self.charge)

    def add_scales(self, y, scales, points, row, steps, member, first, last, change):
        widths = y.new_tensor([s * s for _, s in scales])
        for l, (w, s) in enumerate(scales):
            if w > 0.0:
                total = self._pairs(y, widths=widths, level=l)
                self._change(y, row, steps, member, s * s, w, change, total=total)
