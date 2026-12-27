"""Independent, fixed-order query reductions on the host.

Each operator is optional. Leave unsupported layouts and callers with a
foreign tensor implementation on their original array path. In particular
NumPy can split a very long sum into more than one internal buffer.
"""
from __future__ import annotations

import numpy as np

from .. import _arrays as xp, _host
from .._native.buffer import View
from .ops import det_sum


def verify_offers(x, query, centers, lists, low, offer, ids, unsure, bound):
    if not _host.available() or not isinstance(query, View) or query.shape[1] > np.getbufsize():
        return False
    arrays = x, query, centers, lists, low, offer, ids, unsure
    return _host.run("verify_offers", arrays, (bound,))


def chart_weights(reference, place, ids):
    if not _host.available() or not isinstance(place, View) or max(place.shape[1], ids.shape[1]) > np.getbufsize():
        return None
    out = xp.empty(ids.shape, dtype=xp.float32)
    if _host.run("chart_weights", (reference, place, ids, out), ()):
        return out
    return None


def _pairs(a, b):
    result = xp.empty((len(a), len(b)), dtype=xp.float64)
    if _host.run("pair_distances", (a.double().contiguous(), b.double().T.contiguous(), result), ()):
        return result
    return None


def distortion(x, y, state, sx, sy, distances):
    if not _host.available() or not isinstance(x, View) or not len(y):
        return None
    # Own all three working arrays. A supplied table may itself be a
    # float64 slice of the saved fit; converting its dtype is not a copy.
    p = x.double().contiguous().clone() if distances else _pairs(x, state["mac_c"])
    left = _pairs(y, state["Z_ref"])
    if p is None or left is None:
        return None
    right = xp.empty_like(left)
    if not _host.run("ratios", (p, left, right), (sx, sy, xp.finfo(y.dtype).eps)):
        return None
    # Keep the same array logarithm as the unfused implementation, even
    # near equal probabilities where the two log terms nearly cancel.
    np.log(left.numpy(), out=left.numpy())
    np.log(right.numpy(), out=right.numpy())
    mass = state["m_tilde"].double()
    weights = mass / det_sum(mass).clamp_min(1.e-12)
    result = xp.empty(len(y), dtype=xp.float64)
    if _host.run("diagnostic", (p, left, right, weights.contiguous(), result), ()):
        return result.to(y.dtype)
    return None
