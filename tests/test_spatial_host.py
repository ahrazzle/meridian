"""The compiled spatial path keeps every observation in a deterministic order."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from meridian import _arrays as xp, _host


pytestmark = pytest.mark.skipif(not _host.available(), reason="requires the compiled CPU wheel")


def test_spatial_fit_and_queries_do_not_import_a_jit(tmp_path):
    script = """
import os
import sys
import numpy as np

class Reject:
    def find_spec(self, name, *args):
        assert name.split('.')[0] not in {'torch', 'numba', 'llvmlite'}, name

sys.meta_path.insert(0, Reject())
from meridian import MERIDIAN, _host
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
assert _host.available() and os.path.samefile(_host.__file__, sys.argv[2])
rng = np.random.default_rng(615)
x = rng.standard_normal((367, 50), dtype='f')
x[6:9] = x[0]
q = rng.standard_normal((31, x.shape[1]), dtype='f')
# An odd grid lacks the compiled FFT packets. The public two-dimensional
# path must also work without importing a compiler for the strip pass.
odd = MERIDIAN(device='cpu', grid_size=65, n_epochs=30, seed=17).fit_transform(x)
assert odd.shape == (len(x), 2) and np.isfinite(odd).all()
d = cdist(x, x)
d[d > np.median(d)] = 0
for data, query, metric in ((x, q, 'euclidean'), (csr_matrix(d), csr_matrix(cdist(q, x)), 'precomputed')):
    model = MERIDIAN(device='cpu', n_epochs=30, n_components=3, seed=17, metric=metric).fit(data)
    old = model.embedding_.copy()
    assert old.shape == (len(x), 3) and np.isfinite(old).all()
    result = model.transform_with_diagnostics(query)
    assert np.isfinite(result['Y']).all()
    model.save(sys.argv[1])
    saved = MERIDIAN.load(sys.argv[1])
    np.testing.assert_array_equal(saved.transform(query), result['Y'])
    if metric == 'euclidean':
        saved.partial_fit(query, freeze_reference=True, n_update_epochs=6)
        np.testing.assert_array_equal(saved.embedding_[:len(old)], old)
    np.testing.assert_array_equal(model.embedding_, old)
"""
    # Test the same import as this process, whether installed or built in place.
    env = dict(os.environ, PYTHONPATH=str(Path(_host.__file__).resolve().parents[2]))
    subprocess.run([sys.executable, "-Bc", script, str(tmp_path / "state"), _host.__file__], env=env, check=True)


def test_sparse_topk_keeps_the_original_ids_at_the_boundary():
    from meridian import _metrics, _sparse_graph

    rng = np.random.default_rng(91)
    # Repeated columns, explicitly stored zeroes, empty rows and wide
    # equal-distance bands crossing the last slot of the neighborhood.
    n = 79
    lengths = rng.integers(16, n, size=n)
    lengths[1::7] = 0
    offsets = np.r_[0, lengths.cumsum()].astype(np.int64)
    columns = rng.integers(0, n, offsets[-1], dtype=np.int64)
    values = rng.integers(0, 4, len(columns)).astype(np.float64)
    for exclude in (False, True):
        args = offsets, columns, values, 11, exclude
        want = _sparse_graph._extract_csr_topk(*args)
        got = _metrics._extract_csr_topk(*args)
        for a, b in zip(want, got):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('width', [7, 50, 63, 64, 97])
def test_spatial_heap_preserves_probe_order_and_partial_lists(width):
    rng = np.random.default_rng(219)
    n, k = 139, 7
    x = rng.normal(size=(n, width)).astype('f')
    x[1::9] = x[0]
    order = rng.permutation(n).astype(np.int64)
    edges = np.array([0, 1, 1, 14, 31, 48, 78, n], np.int64)
    lists = np.array([[0, 1], [3, 5], [6, 4], [2, 6], [2, 5]], dtype=np.int64)
    query = x[:len(lists)].copy()
    query[0] *= np.float32(1e31)
    threshold = 1e20
    for threads in (1, 4, 8):
        ids = np.empty((len(query), k), np.int64)
        dist = np.empty_like(ids, dtype=np.float32)
        assert _host.invoke('list_heaps', (x, order, edges, query, lists, ids, dist), (0, threshold), threads)
        if threads == 1:
            saved = ids.copy(), dist.copy()
        np.testing.assert_array_equal(ids, saved[0])
        np.testing.assert_array_equal(dist, saved[1])
        inverse = np.argsort(order)
        for i, q in enumerate(query.astype(np.float64)):
            source = np.concatenate([np.arange(edges[j], edges[j + 1]) for j in lists[i]])
            if len(source) < k:
                source = np.arange(n)
            scores = np.linalg.norm(x[source] - q, axis=1)
            chosen = inverse[ids[i]]
            assert np.isin(chosen, source).all()
            np.testing.assert_allclose(dist[i], np.sort(scores)[:k], rtol=2e-6)
            np.testing.assert_allclose(dist[i], np.linalg.norm(x[chosen] - q, axis=1), rtol=2e-6)
            if i == 0:
                # Squared distances cannot separate these candidates even
                # in double precision, but their projections do.
                np.testing.assert_allclose(x[chosen] @ q, np.sort(x[source] @ q)[-k:][::-1], rtol=2e-6)


def test_chart_and_full_population_gradients_keep_their_row_order(monkeypatch):
    from meridian import _arrays as xp, _spatial_cpu as op

    rng = np.random.default_rng(648)
    n, m = 269, 37
    def floats(*shape):
        return xp.from_numpy(rng.standard_normal(shape, dtype='f'))
    def ints(limit, *shape):
        return xp.from_numpy(rng.integers(0, limit, shape, dtype=np.int64))

    y, z = floats(n, 3), floats(m, 3)
    variables = (y, z, floats(m).square(), floats(m).square(), floats(n, m), floats(n).square())
    cp, cl = ints(4, n).int() - 1, ints(4, m).int() - 1
    charts, near = floats(4, n, 3), ints(n, 4, n, 11)
    weights = floats(*near.shape).square()
    weights /= weights.sum(2, keepdim=True)
    steps = np.array([0, 1, 3, 7], np.int32)
    def compute():
        return (op.optimize_cpu_charts(charts.clone(), near, weights, steps),
                op.lmc_pop_grad_cpu(*variables, b2=0.),
                op.lmc_pop_grad_cpu(*variables, comp_pt=cp, comp_lm=cl, n_comp=4, b2=.61))

    with monkeypatch.context() as source:
        source.setattr(_host, '_accelerator', None)
        expected = compute()
    for count in (1, 4, 8):
        monkeypatch.setattr(_host, 'workers', lambda: count)
        got = compute()
        if count == 1:
            one = got
        for ref, a, b in zip(expected, one, got):
            np.testing.assert_array_equal(a.numpy(), b.numpy())
            np.testing.assert_allclose(b.numpy(), ref.numpy(), rtol=2e-5, atol=2e-6)


def test_chart_batch_prefix_has_stable_ties_and_keeps_special_values(monkeypatch):
    from meridian._native.api import from_numpy

    rng = np.random.default_rng(374)
    a = rng.integers(-2, 3, (5, 3, 67)).astype(np.float32)
    a[..., :8] = [np.nan, -0., 0., -np.inf, np.inf, -np.inf, np.nan, 0.]
    src = a.copy()
    x = from_numpy(a)
    ref = a.argsort(axis=-1, kind='stable')
    for workers in (1, 4, 8):
        monkeypatch.setattr(_host, 'workers', lambda: workers)
        for k in (0, 1, 15, 66):
            got = x.topk(k, largest=False)
            ids = ref[..., :k]
            expected = np.take_along_axis(src, ids, axis=-1)
            np.testing.assert_array_equal(got.indices.numpy(), ids)
            np.testing.assert_array_equal(got.values.numpy().view('I'), expected.view('I'))
    np.testing.assert_array_equal(a.view('I'), src.view('I'))


# Exercise the same host namespace as fit(), even when a neighboring
# test imported a tensor library with different reductions and exp().
@xp.on_host
def test_shells_keep_the_same_pairwise_reduction_for_transposed_rows(monkeypatch):
    from meridian._calibrate_cpu import solve_rows
    from meridian.primitives import _bisect_gaussian_shell, calibrate_local_affinities

    # Include exact ties, one-ulp spans and complete blocks with an
    # incomplete tail. Only the reduction layout should be different.
    rng = np.random.default_rng(784)
    width = 67
    matrix = rng.random((width, 4079), dtype=np.float32)
    matrix[:, :2] = 0
    matrix[:, 2:4] = 1
    matrix[0, 2] = np.nextafter(np.float32(1), np.float32(2))
    dist = xp.from_numpy(matrix.T)
    _, scale, local = calibrate_local_affinities(dist)
    full = _bisect_gaussian_shell(dist, 30)
    for threads in (1, 4, 8):
        monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
        got_scale, got_local = solve_rows(dist, np.log2(width), False)
        got_full = solve_rows(dist, np.log(30), True)
        for expected, got in ((scale, got_scale), (local, got_local), (full, got_full)):
            np.testing.assert_array_equal(got.numpy().view(np.uint32), expected.numpy().view(np.uint32))
