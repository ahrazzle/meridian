"""Shared test fixtures for device resource limits."""

import pytest


@pytest.fixture
def cuda_budget(monkeypatch):
    """Expose one simulated card to both independent CUDA allocators."""
    import torch
    from meridian._native.api import cuda

    def report(name, replacement):
        monkeypatch.setattr(torch.cuda, name, replacement)
        monkeypatch.setattr(cuda, name, staticmethod(replacement))

    return report
