r"""Tests for heimdall.model.decoders."""

import torch

from heimdall.model.decoders import Decoder

CONFIG = {
    "hid_channels": [8, 16, 32, 64, 192, 384],
    "hid_blocks": [3, 3, 3, 3, 4, 4],
    "kernel_size": [5, 3, 3],
    "stride": [[2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 1, 1], [1, 1, 1]],
    "periodic": [-1],
}


def test_decoder_latent_shape() -> None:
    r"""Determines if the decoder of GLORYS starts from the latent grid of its encoder."""

    decoder = Decoder("glorys", 128, coarsening=4, **CONFIG)

    assert decoder.latent_shape == [3, 63, 135]
    assert decoder.shape == [48, 504, 1080]


def test_decoder_head() -> None:
    r"""Determines if the residual block added on the decoded fields keeps their shape and has its own weights."""

    config = {"hid_channels": [4, 8], "hid_blocks": [1, 1], "kernel_size": 3, "stride": 2}
    decoder = Decoder("wind_asc", 8, head_factor=2, **config)
    x = decoder(torch.randn(1, 8, *decoder.latent_shape))

    assert list(x.shape) == [1, 2, *decoder.shape]
    assert any(name.startswith("head.") for name, _ in decoder.named_parameters())
