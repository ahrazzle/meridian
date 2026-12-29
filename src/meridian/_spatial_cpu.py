"""CPU spatial operators. The array code is shared by both host executors.

The compiled extension owns no Python objects between calls. The portable
kernels in ``_cpu`` are imported only when a requested operation needs them.
"""
from __future__ import annotations

import math
import threading

import numpy as np
from scipy.sparse import csr_matrix

from . import _arrays as xp, _host
from ._host.ops import addmm_bt, mm_bt
from .primitives import far_norm_threshold


def ivf_knn(x, centers, assignment, q, k, n_probe, exclude_self):
    """Contiguous inverted lists, searched per query rather than per center."""
    if k <= 0 or n_probe <= 0:
        raise ValueError('k and n_probe must be positive')
    # At k^2 >= N a dense scan is cheaper than neighbor-of-neighbor search.
    n_probe = len(centers) if exclude_self and k*k >= len(x) else min(n_probe, len(centers))
    lists, rows = assignment.numpy(), x.numpy()
    counts = np.bincount(lists, minlength=len(centers))
    if (lists[1:] >= lists[:-1]).all():                                          # the rows lie list by list already
        order, by_list = np.arange(len(lists)), np.ascontiguousarray(rows)
    else:
        order = np.argsort(lists, kind='stable')
        by_list = np.ascontiguousarray(rows[order])
    offsets = np.r_[0, np.cumsum(counts)]
    probes = xp.empty((len(q), n_probe), dtype=xp.long)
    norms = centers.square().sum(1)
    far_thresh = 0.0 if exclude_self else far_norm_threshold(q.dtype)
    for start in range(0, len(q), 4096):
        sl = slice(start, start + 4096)
        qb = q[sl]
        if not exclude_self:
            far_mask = ~(xp.linalg.vector_norm(qb, dim=1) <= far_thresh)
            if bool(far_mask.any().item()):
                near_ids = xp.nonzero(~far_mask, as_tuple=False).squeeze(1)
                if near_ids.numel() > 0:
                    d2_n = addmm_bt(norms, qb[near_ids], centers, alpha=-2.0)
                    probes[start + near_ids] = d2_n.topk(n_probe, largest=False, sorted=False).indices
                far_ids = xp.nonzero(far_mask, as_tuple=False).squeeze(1)
                qf = qb[far_ids]
                # Scale-normalized ranking omits ||q||^2 and stays finite for any finite float32 query.
                q_len = xp.linalg.vector_norm(qf.double(), dim=1).clamp_min(1.0)
                inv_s = (1.0 / q_len).to(qf.dtype)
                qf_s = (qf.double() / q_len[:, None]).to(qf.dtype)
                sf = mm_bt(qf_s, centers)
                sf.mul_(-2.0)
                sf.addcmul_(inv_s[:, None], norms.unsqueeze(0))
                probes[start + far_ids] = sf.topk(n_probe, largest=False, sorted=False).indices
                continue
        # The query norm is common to every center and cancels in the ranking.
        d2 = addmm_bt(norms, qb, centers, alpha=-2.0)
        probes[sl] = d2.topk(n_probe, largest=False, sorted=False).indices
    args = by_list, order, offsets, np.ascontiguousarray(q.numpy()), probes.numpy()
    shape = len(q), k
    if _host.available():
        idx = np.empty(shape, dtype=np.int64)
        dist = np.empty(shape, dtype=np.float32)
    if not _host.available() or not _host.invoke("list_heaps", (*args, idx, dist), (exclude_self, far_thresh)):
        from ._cpu import _compute, _scan_lists
        idx, dist = _compute(_scan_lists, *args, k, exclude_self, far_thresh)
    if exclude_self and n_probe < len(centers):
        x_cpu = np.ascontiguousarray(rows)
        if _host.available():
            result = np.empty_like(idx)
        if _host.available() and _host.invoke("refine_heaps", (x_cpu, idx, result, dist)):
            idx = result
        else:
            from ._cpu import _compute, _refine
            idx, dist = _compute(_refine, x_cpu, idx)
    return xp.from_numpy(idx), xp.from_numpy(dist)


class Attraction:
    """Convert a fixed graph only once; coordinates change each epoch."""
    def __init__(self, n, src, dst, weight):
        graph = csr_matrix((weight.numpy(), (src.numpy(), dst.numpy())), shape=(n, n))
        self.arrays = graph.indptr, graph.indices, graph.data

    def __call__(self, y, scale, c_tail: float = 0.01):
        if y.shape[1] == 3 and _host.available():
            out = np.empty_like(y.numpy())
            if _host.invoke("pull3", (y.numpy(), *self.arrays, out), (c_tail,)):
                return xp.from_numpy(out).mul_(scale)
        from ._cpu import _attraction, _attraction_3d, _compute
        fn = _attraction if y.shape[1] == 2 else _attraction_3d
        return xp.from_numpy(_compute(fn, y.numpy(), *self.arrays, np.float32(c_tail))).mul_(scale)

    def with_cauchy_p3m_3d(self, y, att_scale, c_tail, rep_scale, h):
        args = (y.numpy(), *self.arrays)
        if _host.available():
            att = np.empty_like(args[0])
            p3m = np.empty_like(att)
            if _host.invoke("pull_and_correct3", (*args, att, p3m), (c_tail, att_scale, rep_scale, h*h)):
                return xp.from_numpy(att), xp.from_numpy(p3m)
        from ._cpu import _attraction_and_cauchy_p3m_3d, _compute
        att, p3m = _compute(_attraction_and_cauchy_p3m_3d, *args, np.float32(att_scale),
                            np.float32(c_tail), np.float32(rep_scale), np.float32(h*h))
        return xp.from_numpy(att), xp.from_numpy(p3m)


class Landmarks:
    """The fixed sparse map between landmarks and particles, in both directions."""
    def __init__(self, indices, weights, mass):
        self.args = indices.numpy(), weights.numpy()
        self.mass = mass.numpy()

    def reduce(self, y):
        if y.shape[1] == 3 and _host.available():
            z = np.empty((len(self.mass), 3), dtype=np.float32)
            if _host.invoke("push_to_patch3", (y.numpy(), *self.args, z, self.mass)):
                return xp.from_numpy(z)
        from ._cpu import _reduce_landmarks, _reduce_landmarks_3d
        fn = _reduce_landmarks if y.shape[1] == 2 else _reduce_landmarks_3d
        return xp.from_numpy(fn(y.numpy(), *self.args, self.mass))

    def spread(self, g):
        if g.shape[1] == 3 and _host.available():
            values = np.empty((len(self.args[0]), 3), dtype=np.float32)
            if _host.invoke("pull_from_patch3", (g.numpy(), *self.args, values)):
                return xp.from_numpy(values)
        from ._cpu import _compute, _spread_landmarks, _spread_landmarks_3d
        fn = _spread_landmarks if g.shape[1] == 2 else _spread_landmarks_3d
        return xp.from_numpy(_compute(fn, g.numpy(), *self.args))


def mesh_limits_3d(y, q: float = 0.0005):
    """Linear quantiles at q and 1-q, retaining both adjacent order statistics."""
    n = len(y)
    rank = (n - 1) * q
    k = int(rank)
    if not 0 <= k < n - 1:
        from ._cpu import _compute, _mesh_limits_3d
        return xp.from_numpy(_compute(_mesh_limits_3d, y.numpy(), float(q)))
    frac = rank - k
    ends = [k, n - 1 - k, k + 1, n - 2 - k]
    selected = np.partition(y.numpy(), ends, axis=0)[ends].astype(np.float64)
    return xp.from_numpy(((1 - frac) * selected[:2] + frac * selected[2:]).astype(np.float32))


_MESH3D_TLS = threading.local()


def _mesh3d_buffers(g: int):
    """Reuse one padded real grid, one force spectrum and three cropped fields."""
    cache = getattr(_MESH3D_TLS, "buf", None)
    if cache is not None and cache[0] == g:
        return cache[1]
    n = 2 * g
    buf = (np.empty((n, n, n), dtype=np.float32),
           np.empty((n, n, g + 1), dtype=np.complex64),
           np.empty((3, g, g, g), dtype=np.float32))
    _MESH3D_TLS.buf = (g, buf)
    return buf


class Mesh3D:
    """Octant DCT-I/DST-I kernels, Parseval energy and pruned inverse transforms."""
    def __init__(self, y, origin, inv_h, size, mass, drop_outside: bool = False):
        if mass is None:
            mass = y.new_ones(len(y))
        self.points = y.numpy(), origin.numpy(), np.float32(inv_h), mass.numpy()
        self.size = int(size)
        self.grid = np.zeros((size, size, size), dtype=np.float32)
        self.arrays = self.points[0], self.points[1], self.points[3]
        self.sizes = (self.size, self.points[2])
        if not _host.invoke("deposit3", (*self.arrays, self.grid), (*self.sizes, bool(drop_outside))):
            from ._cpu import _mass_grid_3d
            _mass_grid_3d(*self.points, self.grid, bool(drop_outside))

    def diagonal(self, h):
        """Subtract only particles included in the cropped source grid."""
        if _host.available():
            energy = np.empty(len(self.points[0]), dtype=np.float64)
            used = np.empty(1, dtype=np.int64)
            if _host.invoke("diagonal3", (*self.arrays, energy, used), (*self.sizes, float(h)**2)):
                return float(np.sum(energy[:used[0]]))
        g = self.size
        y_np, orig_np, inv_h_f, m_np = self.points
        top = float(g) - 1.0001
        ux = (y_np[:, 0] - orig_np[0]) * float(inv_h_f)
        uy = (y_np[:, 1] - orig_np[1]) * float(inv_h_f)
        uz = (y_np[:, 2] - orig_np[2]) * float(inv_h_f)
        ok = (ux >= 0.0) & (ux <= top) & (uy >= 0.0) & (uy <= top) & (uz >= 0.0) & (uz <= top)
        fx64 = ux[ok].astype(np.float64) - np.floor(ux[ok].astype(np.float64))
        fy64 = uy[ok].astype(np.float64) - np.floor(uy[ok].astype(np.float64))
        fz64 = uz[ok].astype(np.float64) - np.floor(uz[ok].astype(np.float64))
        px = 2.0 * fx64 * (1.0 - fx64); py = 2.0 * fy64 * (1.0 - fy64); pz = 2.0 * fz64 * (1.0 - fz64)
        e0 = (1.0 - px) * (1.0 - py) * (1.0 - pz)
        e1 = px * (1.0 - py) * (1.0 - pz) + (1.0 - px) * py * (1.0 - pz) + (1.0 - px) * (1.0 - py) * pz
        e2 = px * py * (1.0 - pz) + px * (1.0 - py) * pz + (1.0 - px) * py * pz
        e3 = px * py * pz
        h2_f = float(h) * float(h)
        q_ii = e0 + e1 / (1.0 + h2_f) + e2 / (1.0 + 2.0 * h2_f) + e3 / (1.0 + 3.0 * h2_f)
        return float(np.sum((m_np[ok].astype(np.float64) ** 2) * q_ii))

    def repulsion(self, h, core, beta, box_cache=None):
        from scipy import fft

        g = self.size
        g2 = 2 * g
        workers = min(xp.get_num_threads(), _host.workers())

        # Octant kernel transforms (1/8 volume of full padded 3D grid), cached across non-refresh epochs
        ckey3 = (g, float(h), bool(core))
        cached3 = None if box_cache is None else box_cache.get("_cpu_ker3")
        if cached3 is not None and cached3[0] == ckey3:
            potential, force = cached3[1], cached3[2]
        else:
            potential = np.empty((g+1, g+1, g+1), np.float32)
            force = np.empty((g-1, g+1, g+1), np.float32)
            if not _host.invoke("octant3", (potential, force), (g, h, core)):
                from ._cpu import _compute, _kernel_octant_3d
                potential, force = _compute(_kernel_octant_3d, g, np.float32(h), core)
            potential = fft.dctn(potential, type=1, workers=workers, overwrite_x=True)
            force = fft.dct(force, type=1, axis=2, workers=workers, overwrite_x=True)
            force = fft.dct(force, type=1, axis=1, workers=workers, overwrite_x=True)
            force = fft.dst(force, type=1, axis=0, workers=workers, overwrite_x=True)
            if box_cache is not None:
                box_cache["_cpu_ker3"] = (ckey3, potential, force)

        pad, spec_np, f_xyz = _mesh3d_buffers(g)
        pad.fill(0)
        pad[:g, :g, :g] = self.grid
        # PocketFFT may use a different butterfly for the scalar tail.
        # Assign whole packets of 16 float32 lines to each worker.
        def team(lines):
            return math.gcd(workers, lines // 16) if lines % 16 == 0 else 1

        # 2g divides the line count in each dimension of the forward FFT.
        dens_np = np.ascontiguousarray(fft.rfftn(pad, workers=team(g2)))

        z_self3 = self.diagonal(h)

        total = 1e-12
        energy = np.empty(g2, dtype=np.float64)
        for ax in (0, 1, 2):
            arrays = (dens_np.view(np.float32), potential, force, spec_np.view(np.float32), energy)
            if not _host.invoke("field_spectrum3", arrays, (g, ax)):
                from ._cpu import _compute, _multiply_axis_and_energy_3d
                energy = _compute(_multiply_axis_and_energy_3d, dens_np, potential, force, ax, spec_np)
            if ax == 0:
                total = max(float(np.sum(np.asarray(energy), dtype=np.float64)) / float(g2 * g2 * g2) - z_self3, 1e-12)
            # The first sweep still sees 2g full rows. After cropping,
            # separate the Nyquist column if it alone limits the team.
            a = fft.ifft(spec_np, axis=0, workers=team(g2 * (g + 1)), overwrite_x=True)[:g]
            if g % 16 == 0 and team(g) < team(g * g):
                a[:, :, :g] = fft.ifft(a[:, :, :g], axis=1, workers=team(g * g), overwrite_x=True)
                a[:, :, g:] = fft.ifft(a[:, :, g:], axis=1, workers=team(g), overwrite_x=True)
                b = a[:, :g]
            else:
                b = fft.ifft(a, axis=1, workers=team(g * (g + 1)), overwrite_x=True)[:, :g]
            f_xyz[ax] = fft.irfft(b, n=g2, axis=2, workers=team(g * g), overwrite_x=True)[:, :, :g]

        f_pts = np.empty_like(self.points[0])
        if not _host.invoke("gather3", (*self.arrays, f_xyz, f_pts), self.sizes):
            from ._cpu import _compute, _field_at_points_3d
            f_pts = _compute(_field_at_points_3d, *self.points, f_xyz[0], f_xyz[1], f_xyz[2])
        return xp.from_numpy(f_pts).mul_(-4.0 * beta / total), total


def optimize_cpu_charts(y, idx, weights, steps, w_iso=0.0):
    """Compiled local chart refinement for 2D, 3D, and general d-D on CPU."""
    arr = y.contiguous().numpy()
    G = arr.shape[0]
    if isinstance(w_iso, xp.Tensor):
        w_arr = w_iso.detach().cpu().to(xp.float32).clamp(0.0, 1.0).contiguous().numpy()
    elif isinstance(w_iso, np.ndarray):
        w_arr = np.clip(w_iso.astype(np.float32, copy=False), 0.0, 1.0)
    else:
        w_arr = np.full(G, max(0.0, min(1.0, float(w_iso))), dtype=np.float32)
    if isinstance(steps, xp.Tensor):
        s_arr = steps.detach().cpu().to(xp.int32).contiguous().numpy()
    elif isinstance(steps, np.ndarray):
        s_arr = steps.astype(np.int32, copy=False)
    else:
        s_arr = np.full(G, int(steps), dtype=np.int32)
    dim = arr.shape[2]
    if dim == 3 and _host.available():
        from ._charts import _CHART_CONST
        rule = tuple(_CHART_CONST[key] for key in (
            "t_floor_c", "lr_base_0", "lr_base_w", "att_mult_w", "bw_iters", "bw_tol",
            "bw_deriv_min", "bw_step_cap", "ed_w", "mom_b", "rms_b",
        ))
        if _host.invoke("chart3", (arr, idx.numpy(), weights.numpy(), s_arr, w_arr), rule):
            return xp.from_numpy(arr)
    from ._cpu import _compute, _chart_cpu_2d, _chart_cpu_3d, _chart_cpu_nd
    fn = _chart_cpu_2d if dim == 2 else (_chart_cpu_3d if dim == 3 else _chart_cpu_nd)
    _compute(fn, arr, idx.numpy(), weights.numpy(), s_arr, w_arr)
    return xp.from_numpy(arr)


def jacobs_step_cpu(y, vel, gains, grad, lr: float, mom: float):
    if _host.invoke("momentum", (y.numpy(), vel.numpy(), gains.numpy(), grad.numpy()), (lr, mom)):
        return
    from ._cpu import _compute, _jacobs_step_cpu
    _compute(_jacobs_step_cpu, y.numpy(), vel.numpy(), gains.numpy(), grad.numpy(), float(lr), float(mom))


def lmc_grad_bal_cpu(y, y_lm, b_tgt, w_row=None):
    """Balanced landmark-correlation gradient; callers passing w_row must ensure sum(w_row) == N and weight-centered b_tgt."""
    has_w = 1 if w_row is not None else 0
    w_arr = w_row.contiguous().numpy() if w_row is not None else np.empty(1, dtype=np.float32)
    if y.shape[1] == 3 and _host.available():
        out = np.empty_like(y.numpy())
        if _host.invoke("balanced3", (y.numpy(), y_lm.numpy(), b_tgt.numpy(), w_arr if has_w else None, out)):
            return xp.from_numpy(out)
    from ._cpu import _compute, _lmc_grad_bal_cpu
    return xp.from_numpy(_compute(_lmc_grad_bal_cpu, y.numpy(), y_lm.numpy(), b_tgt.numpy(), w_arr, has_w))


def lmc_pop_grad_cpu(y, z, tv_ex, q_lm, b_tgt, p_row, comp_pt=None, comp_lm=None, n_comp: int = 1, comp_off=None, comp_cols=None, b2: float = 1.0):
    """Frozen one-ended whole-patch correlation gradient on CPU (row-major (N, L) b_tgt)."""
    has_comp = 1 if (comp_pt is not None and comp_lm is not None) else 0
    if has_comp and int(n_comp) <= 0:
        return xp.zeros_like(y)
    if has_comp and (comp_off is None or comp_cols is None):
        cl_np = comp_lm.contiguous().numpy(); nc_i = int(n_comp)
        bks = [np.flatnonzero(cl_np == ci).astype(np.int32) for ci in range(nc_i)]
        offs = np.zeros((nc_i + 1,), dtype=np.int32)
        for ci, bk in enumerate(bks): offs[ci + 1] = offs[ci] + len(bk)
        co_a = offs; cc_a = np.concatenate(bks) if offs[-1] > 0 else np.zeros((0,), dtype=np.int32)
    else:
        co_a = comp_off.contiguous().numpy() if has_comp else np.zeros(1, dtype=np.int32)
        cc_a = comp_cols.contiguous().numpy() if has_comp else np.zeros(1, dtype=np.int32)
    cp_a = comp_pt.contiguous().numpy() if has_comp else np.zeros(1, dtype=np.int32)
    fields = tuple(t.contiguous().numpy() for t in (y, z, tv_ex, q_lm, b_tgt, p_row))
    groups = int(max(n_comp, 1))
    if y.shape[1] == 3 and _host.available():
        out = np.empty_like(fields[0])
        comp = (cp_a, co_a, cc_a) if has_comp else (None, None, None)
        if _host.invoke("population3", (*fields, *comp, out), (groups, b2)):
            return xp.from_numpy(out)
    from ._cpu import _compute, _lmc_pop_grad_2d_cpu, _lmc_pop_grad_cpu
    fn = _lmc_pop_grad_2d_cpu if int(y.shape[1]) == 2 else _lmc_pop_grad_cpu
    return xp.from_numpy(_compute(fn, *fields, cp_a, co_a, cc_a, groups, has_comp, float(b2)))


def snn_cosine_cpu(knn_idx_t, p_mat_t, valid_t=None):
    """CPU fast path for exact SNN cosine overlap S_ij (matches GPU searchsorted < 1e-6)."""
    n, k = int(knn_idx_t.shape[0]), int(knn_idx_t.shape[1])
    p_np = p_mat_t.detach().to(xp.float32).contiguous().numpy()
    if valid_t is not None:
        v_np = valid_t.detach().to(xp.bool).contiguous().numpy()
        p_np = np.where(v_np, p_np, np.float32(0.0))
        idx_raw = knn_idx_t.detach().to(xp.int64).contiguous().numpy()
        idx_safe = np.where(v_np & (idx_raw >= 0) & (idx_raw < n), idx_raw, n)
        valid_i8 = v_np.astype(np.int8)
    else:
        idx_raw = knn_idx_t.detach().to(xp.int64).contiguous().numpy()
        idx_safe = np.where((idx_raw >= 0) & (idx_raw < n), idx_raw, n)
        valid_i8 = np.ones((n, k), dtype=np.int8)
    norms = np.sqrt(np.maximum((p_np.astype(np.float64) ** 2).sum(axis=1, keepdims=True), 1e-24)).astype(np.float32)
    p_un = (p_np / norms).astype(np.float32)
    ord_s = np.argsort(idx_safe, axis=1)
    rows = np.arange(n)[:, None]
    nb_s = np.ascontiguousarray(idx_safe[rows, ord_s], dtype=np.int64)
    pw_s = np.ascontiguousarray(p_un[rows, ord_s], dtype=np.float32)
    if _host.available():
        out = np.empty((n, k), dtype=np.float32)
        if _host.invoke("neighbor_overlap", (nb_s, pw_s, idx_raw, valid_i8.view(np.uint8), out)):
            return xp.from_numpy(out).to(dtype=p_mat_t.dtype)
    from ._cpu import _snn_cosine_cpu_kernel
    S_np = _snn_cosine_cpu_kernel(nb_s, pw_s, np.ascontiguousarray(idx_raw, dtype=np.int64), valid_i8, n)
    return xp.from_numpy(S_np).to(dtype=p_mat_t.dtype)
