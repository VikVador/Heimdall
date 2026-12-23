r"""Tests for heimdall.model.autoencoders."""

import pytest
import torch

from heimdall.model.autoencoders import AutoEncoder, loss_masked


def test_loss_masked_typical() -> None:
    r"""Determines if only the points of the mask count, each one weighing the same."""

    target = torch.zeros(1, 2, 3, 4)
    x = torch.ones(1, 2, 3, 4)
    x[0, 1] = 3.0
    mask = torch.zeros(1, 2, 3, 4, dtype=torch.bool)
    mask[0, 0, 0, :2] = True
    mask[0, 1, 0, 0] = True

    # Two points with an error of 1 and one point with an error of 3, the others masked
    assert loss_masked(x, target, mask).item() == pytest.approx((1 + 1 + 9) / 3)


def test_loss_masked_empty() -> None:
    r"""Determines if a day without any observed point gives a zero loss instead of a division by zero."""

    x = torch.randn(2, 1, 5, 5)
    mask = torch.zeros(2, 1, 5, 5, dtype=torch.bool)

    loss = loss_masked(x, torch.zeros_like(x), mask)

    assert loss.item() == 0.0
    assert torch.isfinite(loss)


def test_autoencoder_mismatch() -> None:
    r"""Determines if an encoder and a decoder of different latent channels are refused."""

    encoder = {"modality": "glorys", "lat_channels": 128, "coarsening": 4}
    decoder = {"modality": "glorys", "lat_channels": 64, "coarsening": 4}

    with pytest.raises(AssertionError):
        AutoEncoder(encoder, decoder)
