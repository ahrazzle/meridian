"""The batched host operators have the same ordering and arithmetic as the array path."""
from types import SimpleNamespace

import numpy as np
import pytest

from meridian import _arrays as xp, _host, _graph_cuda, _place, ood
from meridian._host import locate


pytestmark = pytest.mark.skipif(not _host.available(), reason="requires the compiled CPU wheel")


def _equal(a, b):
    assert a.dtype == b.dtype
    np.testing.assert_array_equal(a.numpy(), b.numpy())


@pytest.mark.parametrize("d", [1, 15, 30, 129, 1031])
@xp.on_host
def test_shortlist_respects_ties_empty_lists_and_the_roundoff_bound(d, monkeypatch):
    rng = np.random.default_rng(553)
    n, m, k = 147, 19, 13
    x = rng.standard_normal((n, d), dtype="f")
    x[4:29] = x[0]
    q = x[:m].copy()
    q[9:] = rng.standard_normal((m - 9, d), dtype="f")
    labels = np.repeat(np.arange(6), (0, 3, 50, 51, 41, 2))
    centers = rng.standard_normal((6, d), dtype="f")
    tab = rng.integers(0, 6, size=(m, 3), dtype=np.int16)
    tab[:4] = [[0, 0, 0], [1, 0, 5], [4, 1, 4], [2, 3, 5]]
    frame = _graph_cuda.ListSearch(*map(xp.from_numpy, (x, labels, centers)), 3)
    q, tab = map(xp.from_numpy, (q, tab))
    with monkeypatch.context() as local:
        local.setattr(locate, "verify_offers", lambda *args: False)
        expected = frame._scan_on_cpu(q, tab, k)
    assert (expected.numpy()[0] == -1).all()
    assert (expected.numpy()[1] >= 0).sum() == 5
    verify = locate.verify_offers

    def required(*args):
        assert verify(*args)
        return True

    monkeypatch.setattr(locate, "verify_offers", required)
    for workers in (1, 4, 8):
        monkeypatch.setattr(_host, "workers", lambda: workers)
        _equal(frame._scan_on_cpu(q, tab, k), expected)


@pytest.mark.parametrize("d,k", [(2, 1), (2, 30), (3, 7), (7, 129)])
@xp.on_host
def test_chart_weights_preserve_the_uniform_and_weighted_cases(d, k, monkeypatch):
    rng = np.random.default_rng(8841)
    n, m = 173, 43
    reference = xp.from_numpy(rng.standard_normal((n, d), dtype="f"))
    query = xp.from_numpy(rng.standard_normal((m, d), dtype="f"))
    ids = xp.from_numpy(rng.integers(0, n, (m, k), dtype=np.int64))
    ids[0] = 2
    ids[1] = 3
    query[0] = reference[2]
    with monkeypatch.context() as local:
        local.setattr(locate, "chart_weights", lambda *args: None)
        expected = _place.FinishedMap._weights(SimpleNamespace(Y=reference), query, ids)
    for workers in (1, 4, 8):
        monkeypatch.setattr(_host, "workers", lambda: workers)
        _equal(locate.chart_weights(reference, query, ids), expected)
    # A strided input must reach the same fallback, not a partial result.
    assert locate.chart_weights(reference, query[::2], ids[::2]) is None
    _equal(_place.FinishedMap._weights(SimpleNamespace(Y=reference), query[::2], ids[::2]), expected[::2])


@pytest.mark.parametrize("supplied", [True, False])
@xp.on_host
def test_distortion_is_mass_weighted_and_does_not_overwrite_queries(supplied, monkeypatch):
    rng = np.random.default_rng(8423)
    m, k, d = 69, 97, 53
    features = rng.normal(size=(m, k if supplied else d))
    if supplied:
        features = np.abs(features)
        features[0, 0] = np.inf
    x = xp.from_numpy(features)
    before = features.copy()
    y = xp.from_numpy(rng.standard_normal((m, 3), dtype="f"))
    state = dict(mac_c=xp.from_numpy(rng.standard_normal((k, d), dtype="f")),
                 Z_ref=xp.from_numpy(rng.standard_normal((k, 3), dtype="f")),
                 m_tilde=xp.from_numpy(rng.random(k)))
    y[3] = state["Z_ref"][0]
    if not supplied:
        x[3] = state["mac_c"][0].double()
        before = features.copy()
    with monkeypatch.context() as local:
        local.setattr(locate, "distortion", lambda *args: None)
        expected = ood._distortion(x, y, state, 0.75, 1.2, distances=supplied)
    for workers in (1, 4, 8):
        monkeypatch.setattr(_host, "workers", lambda: workers)
        _equal(locate.distortion(x, y, state, 0.75, 1.2, supplied), expected)
        np.testing.assert_array_equal(features, before)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("features,dimensions", [(30, 2), (257, 3)])
@xp.on_host
def test_chart_products_do_not_require_a_batch_cube(batch, features, dimensions, monkeypatch):
    rng = np.random.default_rng(893)
    n, m, k = 79, 31, 15
    r = n + (m if batch else 0)
    X, x, Y = (xp.from_numpy(rng.standard_normal(shape, dtype="f"))
               for shape in ((n, features), (m, features), (r, dimensions)))
    x[3] = X[7]
    spacing = xp.from_numpy(rng.uniform(0.1, 2.0, r).astype("f"))
    listed = xp.from_numpy(rng.integers(0, 19, r).astype("f"))
    chart = _place.FinishedMap(X, Y, spacing, listed, k)
    ids = xp.from_numpy(rng.integers(0, n, (m, k), dtype=np.int64))
    distances = xp.from_numpy(rng.uniform(0.01, 1.0, (m, k)).astype("f"))
    ids[3, 0], distances[3, 0] = 7, 0.0
    # Include offsets that fall in the middle of the new block of rows.
    monkeypatch.setattr(_place, "_WORK_BYTES", 7 * 4 * (2 * k) * (2 * k + 1))
    call = _host.run
    with monkeypatch.context() as local:
        local.setattr(_host, "run", lambda name, *args: name != "place_chart" and call(name, *args))
        expected = chart.place(x, ids, distances, 3, gram=True, batch=batch)

    def no_cube(*args):
        raise AssertionError("created an intermediate table of feature products for the entire block")

    monkeypatch.setattr(_place, "products", no_cube)
    for threads in (1, 4, 8):
        monkeypatch.setattr(_host, "workers", lambda: threads)
        got = chart.place(x, ids, distances, 3, gram=True, batch=batch)
        for actual, reference in zip(got, expected):
            _equal(actual, reference)
        placed, slope = chart.place(x, ids, distances, 3, batch=batch)
        assert slope is None
        _equal(placed, expected[0])
