"""Append uses the same statistic as a query, including the taper."""
import pytest
import torch

from meridian._incremental import _merge_ood_state_append
from meridian.ood import fit_ood_state, score_ood


def test_append_extends_null_with_query_score():
    ids = torch.tensor([[1, 2], [0, 2], [1, 0], [2, 1], [3, 2]])
    d = torch.tensor([[1., 4.], [1., 3.], [3., 4.], [5., 8.], [11., 16.]])
    state = fit_ood_state(ids, d)
    q, dist = torch.tensor([[0, 1]]), torch.tensor([[2., 3.]])
    novelty, _ = score_ood(q, dist, state)
    updated = _merge_ood_state_append(state, q, dist)
    torch.testing.assert_close(updated["null"], torch.cat([state["null"], novelty]).sort().values)


@pytest.mark.parametrize("pad", [float("nan"), float("inf")])
def test_masked_padding_is_ignored(pad):
    ids = torch.tensor([[1, 0], [0, 1], [1, 0]])
    d = torch.tensor([[1., 0.], [2., 0.], [3., 0.]])
    valid = torch.tensor([[True, False]] * 3)
    state = fit_ood_state(ids, d, valid)
    expected = score_ood(ids, d, state, valid)
    d[:, 1] = pad
    torch.testing.assert_close(fit_ood_state(ids, d, valid), state)
    ids[:, 1] = 999
    torch.testing.assert_close(fit_ood_state(ids, d, valid), state)
    torch.testing.assert_close(score_ood(ids, d, state, valid), expected)
