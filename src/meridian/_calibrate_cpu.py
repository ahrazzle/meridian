"""Complete-shell entropy and local-mass calibration on host arrays.

Use the same exponent, entropy floor and accumulation order as
``primitives``. Row-sized cache tiles share no reductions with each
other; only their scheduling depends on the number of workers.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np

from . import _arrays as xp, _host


F = np.float32


def _solve(d, goal, gaussian, storage):
    low, top = d.min(1, keepdims=True), d.max(1, keepdims=True)
    span = top - low
    has = span > 0
    unit = np.where(has, span, F(1))
    x, p, tmp = storage[:, :d.size].reshape(3, *d.shape)
    np.subtract(d, low, out=x)
    x /= unit
    if gaussian:
        upper = np.where(top > 0, top, F(1))
        ratio = low / upper
        np.divide(d, upper, out=tmp)
        tmp += ratio
        tmp /= F(1) + ratio
        x *= tmp
        np.copyto(x, F(0), where=~has)
    # For complete rows the upper limit in the general bisection need
    # never be extended. At inverse scale 1/10 local mass is at least
    # k*exp(-0.1) >= log2(k) for k>=2. The entropy shortfall from log(k)
    # is the integral of beta*Var(x) for x in [0,1] up to beta=1/10,
    # at most 0.1**2/8 < log(k/(k-1)) for these shells (k<=256).
    lo = np.full_like(unit, math.log(1e-24 if gaussian else 1e-12))
    hi = np.full_like(unit, np.log(F(10)))
    for _ in range(24):
        mid = F(.5) * (lo + hi)
        np.multiply(x, -np.exp(-mid), out=p)
        np.exp(p, out=p)
        total = p.sum(1, keepdims=True)
        if gaussian:
            p /= total
            np.maximum(p, F(1e-12), out=tmp)
            np.log(tmp, out=tmp)
            p *= tmp
            total = -p.sum(1, keepdims=True)
        below = total < goal
        np.copyto(lo, mid, where=below)
        np.copyto(hi, mid, where=~below)
    mid = F(.5) * (lo + hi)
    if gaussian:
        np.multiply(x, -np.exp(-mid), out=p)
        np.exp(p, out=p)
        p /= p.sum(1, keepdims=True)
        return p
    scale = np.maximum(F(1e-30), np.exp(mid))
    sigma = np.where(has, np.clip(scale * unit, np.finfo(F).tiny, np.finfo(F).max), F(1e-30))
    np.divide(-x, scale, out=p)
    np.exp(p, out=p)
    np.maximum(p, F(1e-6), out=p)
    return p, sigma[:, 0]


def _workspace(n, k, step):
    # A tile has at most one MiB of float32 values per plane, unless
    # a row alone is larger. Each worker owns all three of its planes.
    size = min(max(1, (1 << 18) // k), step, max(1, n))
    threads = max(1, min(xp.get_num_threads(), (n + size - 1) // size))
    return size, threads, np.empty((threads, 3, (size * k + 1) & ~1), F)


def solve_rows(distances, goal, gaussian):
    """Calibrate full float32 shells without a graph-sized scratch array.

    All reductions are within one row. Even for transposed input, _solve
    writes probabilities into a contiguous plane, so the reduction order
    agrees with that of the host tensor operations.
    """
    d = distances.numpy()
    n, k = d.shape
    size, threads, planes = _workspace(n, k, max(1, n))
    out = np.empty((n, k), F)
    sigma = None if gaussian else np.empty(n, F)

    def work(part):
        for i in range(part * size, n, threads * size):
            rows = slice(i, i + size)
            result = _solve(d[rows], F(goal), gaussian, planes[part])
            if gaussian:
                out[rows] = result
            else:
                out[rows], sigma[rows] = result

    if threads == 1:
        work(0)
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(work, range(threads)))
    return xp.from_numpy(out) if gaussian else (xp.from_numpy(sigma), xp.from_numpy(out))


def _encode(arr, out):
    np.clip(arr, F(0), F(1), out=arr)
    np.sqrt(arr, out=arr)
    arr *= F(65535)
    np.rint(arr, out=out.view(np.uint16), casting="unsafe")


def affinities(idx, dist, kl, step, *, keep_scale=True):
    n, k = idx.shape
    h0 = F(math.log(min(2 * kl, max(k - 1, 1))))
    h1 = F(math.log(min(3 * kl, max(k - 1, 1))))
    mass = F(math.log2(max(kl, 2)))
    profile = np.empty(idx.shape, np.int16)
    code = np.empty_like(profile)
    sigma = np.empty(n, F) if keep_scale else None
    d = dist.numpy()
    shared = np.empty((min(step, n), k), F)
    size, threads, planes = _workspace(n, k, step)
    local = np.empty((threads, size, kl), F)

    def solve(part, a, b, first):
        buf = planes[part]
        for i in range(a + part * size, b, size * threads):
            sl = slice(i, min(i + size, b))
            x = d[sl]
            if first:
                p = _solve(x, h0, True, buf)
                # Once the bisection ends the first two planes can be
                # reinterpreted as doubles. Preserve the probabilities
                # in the last plane before reusing that storage.
                out = buf[2, :p.size].reshape(p.shape)
                out[:] = p
                sq = buf[:2].reshape(-1).view(np.float64)[:p.size].reshape(p.shape)
                np.square(out, out=sq, dtype='f8')
                out /= np.sqrt(sq.sum(1, keepdims=True)).astype(F)
                _encode(out, profile[sl])
                continue
            v = shared[i - a:sl.stop - a]
            if sigma is not None:
                sigma[sl] = _solve(x[:, :kl], mass, False, buf)[1]
            top = x.max(1, keepdims=True)
            np.maximum(v, F(1e-6), out=v)
            np.sqrt(v, out=v)
            np.sqrt(v, out=v)
            scaled = buf[0, :x.size].reshape(x.shape)
            np.divide(x, np.where(top > 0, top, F(1)), out=scaled)
            np.divide(scaled, v, out=v)
            sharp = local[part, :len(x)]
            sharp[:] = _solve(v[:, :kl], mass, False, buf)[0]
            sharp /= sharp.sum(1, keepdims=True)
            sharp *= F(1 / 3)
            p = _solve(v, h1, True, buf)
            p *= F(2 / 3)
            p[:, :kl] += sharp
            _encode(p, code[sl])

    with ThreadPoolExecutor(max_workers=threads) as pool:
        def traverse(a, b, first):
            jobs = [pool.submit(solve, part, a, b, first) for part in range(threads)]
            for job in jobs:
                job.result()

        traverse(0, n, True)
        for a in range(0, n, step):
            b = min(a + step, n)
            args = idx.numpy(), profile, shared
            if not _host.invoke("shared_neighbours", args, (a, b - a, k)):
                from ._cpu import _compute
                from ._kernels_cpu import shared_neighbours
                _compute(shared_neighbours, *args, a, b - a, k)
            traverse(a, b, False)
    return xp.from_numpy(code), None if sigma is None else xp.from_numpy(sigma)
