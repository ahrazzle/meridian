"""Independent checks on CUDA step recording and the planar force law."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import pickle

import numpy as np
import pytest

from meridian import MERIDIAN, _arrays as xp


@pytest.fixture
def device():
    dev = xp._device(MERIDIAN(device="cuda"))
    if dev is None:
        pytest.skip("requires the native CUDA runtime")
    return dev


@pytest.fixture
def gpu(device):
    from meridian._native import api, runtime

    token = xp._active.set(api)
    try:
        with runtime.execute(device):
            yield api
    finally:
        xp._active.reset(token)
    assert device.depth == 0 and device.planner is None and device.recorder is None


@pytest.mark.parametrize("grid", [None, 96])
def test_initial_patch_fit_is_not_replayed(device, monkeypatch, grid):
    from meridian._native import epochs
    from meridian._targets_cuda import PatchTargets

    # Counting Python calls misses replays. Add one device operation to
    # each pass: every refresh produces one, plus a single initial fit.
    solve, apply = epochs.solve, PatchTargets._pass
    counts = []

    def check(y, graph, links, push, scales, order, *args):
        assert order is not None
        schedule = args[-3]
        refresh = sum(item[3] for item in schedule)
        calls = {id(t): y.new_zeros(1, dtype=xp.int32) for t in order.targets.levels}
        expected = [refresh + int(not t["fresh"]) for t in order.targets.levels]

        def counted(self, level, *a, **kw):
            calls[id(level)].add_(1)
            return apply(self, level, *a, **kw)

        with monkeypatch.context() as local:
            local.setattr(PatchTargets, "_pass", counted)
            solve(y, graph, links, push, scales, order, *args)
        actual = [int(n) for n in calls.values()]
        assert refresh > 1 and actual == expected
        counts.extend(actual)

    monkeypatch.setattr(epochs, "solve", check)
    x = np.random.default_rng(11).standard_normal((791, 13), dtype="f")
    m = MERIDIAN(device="cuda", n_epochs=35, grid_size=grid).fit(x)
    assert counts and m._every_row and np.isfinite(m.embedding_).all()


def test_charged_direct_force_and_moving_pieces(gpu):
    from meridian._native.direct import Direct

    def upload(x):
        return gpu.as_tensor(np.ascontiguousarray(x), device="cuda")

    def compare(x, want):
        # Each output is a warp sum of single precision pair terms.
        got = x.cpu().numpy().astype("d")
        assert np.linalg.norm(got - want) <= 1e-5 * np.linalg.norm(want)

    def cauchy(delta):
        return 1.0 / (1.0 + np.einsum("ijk,ijk->ij", delta, delta))

    rng = np.random.default_rng(53)
    n = 109
    x = rng.normal(size=(n, 2)).astype("f")
    x[::7] = x[0]
    x[1] *= 3000
    c = (rng.lognormal(size=n) / n).astype("f")
    y, charge = upload(x), upload(c)
    field = Direct(n, y.device, lambda _: charge.clone())
    v = x.astype("d")
    delta = v[:, None] - v[None]
    q = cauchy(delta)
    np.fill_diagonal(q, 0.0)
    grad, total = field(y, count=True, renew=True)
    weight = c.astype("d")[:, None] + c.astype("d")[None]
    compare(field.pot, q.sum(1))
    compare(field.held, (q * q).sum(1))
    compare(total, q.sum())
    compare(grad, (-2 / n) * np.einsum("ij,ijk->ik", q * q * weight, delta))

    piece = rng.integers(-1, 5, n, dtype="i")
    row = np.argsort(piece, kind="stable")[np.sort(piece) >= 0].astype("i8")
    owner = piece[row].astype("i8")
    lo = np.searchsorted(owner, owner)
    hi = np.searchsorted(owner, owner, side="right")
    steps = rng.normal(size=(16, 5, 2)).astype("f")
    steps[0] = 0
    original = rng.normal(0, 0.001, (len(steps), len(row))).astype("f")
    out = upload(original)
    field.prepare(y, normalised=True)
    field.add_cost(*map(upload, (x[row], row, steps, owner, lo, hi)), 1.0, 1.0, out)
    field.release()
    expected = original.astype("d")
    others = piece[None] != owner[:, None]
    for j, step in enumerate(steps):
        shifted = (x[row] + step[owner]).astype("d")
        change = cauchy(shifted[:, None] - v[None]) - q[row]
        expected[j] += (0.5 * weight[row] * others * change).sum(1)
    compare(out, expected)
    np.testing.assert_array_equal(out.cpu().numpy()[0], original[0])


@pytest.mark.parametrize("escape", ["none", "read", "return"])
def test_step_scratch_and_host_dependencies(gpu, escape):
    from meridian._native.graph import Steps

    order = np.random.default_rng(17).permutation(407).astype("i8")
    row = gpu.as_tensor(order, device="cuda")
    x = gpu.arange(len(row), dtype=gpu.float32, device="cuda")
    y = gpu.zeros_like(x)
    expected = np.zeros(len(row), dtype="f")
    kept = []
    steps = Steps()

    def advance():
        tmp = x.new_zeros(len(x) + pad)
        tmp[:len(x)].copy_((x + x)[row])
        y.add_(tmp[:len(x)])
        if escape == "return":
            kept.append(tmp)
        elif escape == "read":
            kept.append(float(tmp[0]))

    try:
        for j, pad in enumerate([1, 1, 5000, 3, 5000, 3], 1):
            x.add_(1.0)
            expected += 2 * (order + j)
            steps.run(pad, advance)
            np.testing.assert_array_equal(y.cpu().numpy(), expected)
        if escape == "none":
            assert steps.entries[pad] is not None
        else:
            got = [float(v[0]) for v in kept] if escape == "return" else kept
            np.testing.assert_array_equal(got, 2 * (order[0] + np.arange(1, 7)))
    finally:
        steps.clear()


def test_deferred_rows_are_owned_and_portable(device, tmp_path):
    from meridian._native.reference import Reference

    rng = np.random.default_rng(32)
    x = rng.standard_normal((997, 21), dtype="f")
    x[::9] = x[2]
    q = rng.standard_normal((119, 21), dtype="f")
    m = MERIDIAN(device="cuda", n_epochs=43).fit(x)
    y = m.embedding_.copy()
    ref = m._X_ref
    assert isinstance(ref, Reference) and ref._pending is not None
    expected = ((x.astype("d") - m._x_mean) * (1 / m._x_scale)).astype("f")
    x.fill(8)
    z = m.transform(q)
    assert ref._pending is not None
    with ThreadPoolExecutor(max_workers=2) as pool:
        saved = pool.submit(pickle.dumps, ref, 5)
        view = pool.submit(ref.numpy)
        back = pickle.loads(saved.result()).numpy()
        np.testing.assert_array_equal(view.result(), back)
    np.testing.assert_array_equal(back[m._row_ref.numpy()], expected)
    assert ref._pending is None
    m.save(tmp_path / "map")
    other = MERIDIAN.load(tmp_path / "map")
    np.testing.assert_array_equal(other.transform(q), z)
    np.testing.assert_array_equal(other.embedding_, y)


def test_half_width_ownership_and_checkpoint(device, tmp_path):
    from meridian._native.reference import Reference

    rng = np.random.default_rng(541)
    x = rng.normal(size=(1083, 73)).astype('f2').astype('f')
    x[::29] = x[6]
    x[9, 0] = np.nextafter(np.float16(0), np.float16(1))
    m = MERIDIAN(device="cuda", seed=7, n_epochs=41).fit(x)
    result = m.embedding_.copy()
    expected = ((x.astype('d') - m._x_mean) * (1 / m._x_scale)).astype('f')
    ref = m._X_ref
    assert isinstance(ref, Reference) and ref._packed is not None
    x.fill(1)
    path = tmp_path / 'weights'
    m.save(path)
    other = MERIDIAN.load(path)
    assert other._X_ref._packed is not None
    probe = rng.standard_normal((101, 73), dtype='f')
    placed = m.transform(probe)
    np.testing.assert_array_equal(placed, other.transform(probe))
    assert ref._packed is not None
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(lambda: ref.numpy()[m._row_ref.numpy()])
        b = pool.submit(lambda: pickle.loads(pickle.dumps(ref)).numpy()[m._row_ref.numpy()])
        for arr in (a.result(), b.result()):
            np.testing.assert_array_equal(arr.view('u4'), expected.view('u4'))
    np.testing.assert_array_equal(placed, m.transform(probe))
    np.testing.assert_array_equal(m.embedding_, result)


def test_direct_renew_false_init_matches_mesh(device, gpu):
    """Direct(y, count=True, renew=False) must initialize z=[Z0, Z0] without collapsing charge by 1/Z0."""
    from meridian._native.direct import Direct
    from meridian._repulsion_cuda import CauchyRepulsion2D

    rng = np.random.default_rng(17)
    n = 512
    x = rng.normal(size=(n, 2)).astype("f")
    y = xp.as_tensor(x, device=device.place)
    norm = lambda pot: xp.ones_like(pot) / n
    direct = Direct(n, device.place, norm)
    mesh = CauchyRepulsion2D(n, device.place, grid_size=256, normaliser=norm)

    g_d0, z_d0 = direct(y, count=True, renew=False)
    g_m0, z_m0 = mesh(y, count=True, renew=False)
    z_vec = direct.z.cpu().numpy()
    assert np.isclose(z_vec[0], z_vec[1], rtol=1e-6), f"z[0] != z[1] after renew=False init: {z_vec}"
    assert np.isclose(z_vec[0], float(z_d0.item()), rtol=1e-6)

    y2 = y + 0.01 * xp.as_tensor(rng.normal(size=(n, 2)).astype("f"), device=device.place)
    g_d1, z_d1 = direct(y2, count=True, renew=False)
    g_m1, z_m1 = mesh(y2, count=True, renew=False)
    assert np.isclose(float(direct.charge.mean().item()), float(mesh.charge.mean().item()), rtol=1e-2)
    assert np.isclose(float(g_d1.norm().item()), float(g_m1.norm().item()), rtol=5e-2)


def test_reference_pending_event_and_post_del_trim(device):
    """Reference records a stream event before host read, and deleting the last tensor trims VMM backing."""
    import gc
    from meridian._native import api, runtime
    from meridian._native.reference import Reference

    rng = np.random.default_rng(29)
    x_np = rng.normal(size=(4096, 64)).astype("f")
    with runtime.execute(device):
        x_dev = api.as_tensor(x_np, device=device.place)
        ref = Reference(x_dev)
        assert ref._ready is not None
        got = ref.buffer
        assert ref._ready is None
        np.testing.assert_array_equal(got, x_np)
        del x_dev, ref
    gc.collect()
    assert device.live == 0 and device.depth == 0 and device.pins == 0
    if device.region is not None:
        assert device.region.backed == 0


def test_capture_failure_ends_capture_and_falls_back(device):
    """A failure inside CUDA stream capture must cleanly end capture without poisoning the stream."""
    from meridian._native import api, graph as _graph, runtime

    def broken_record():
        raise _graph._NotStatic("simulated capture failure")

    with runtime.execute(device):
        res = _graph._capture(device, None, broken_record)
        assert res is None
        a = api.arange(16, device=device.place, dtype=api.float32)
        assert float(a.sum().item()) == 120.0
