r"""Tests for heimdall.model.tiles and the tiled levels of the encoders and decoders."""

import pytest
import torch

from heimdall.model.decoders import Decoder
from heimdall.model.encoders import Encoder
from heimdall.model.tiles import tiled

CONFIG = {
    "hid_channels": [4, 8, 16],
    "hid_blocks": [1, 1, 1],
    "kernel_size": 3,
    "stride": 2,
    "periodic": [-1],
}
TILES = {"tiles": 4, "tiles_levels": 2, "tiles_halo": 16}


def test_tiled_typical() -> None:
    r"""Determines if a periodic convolution gives the same output and gradients tile by tile as on the whole grid."""

    torch.manual_seed(0)
    conv = torch.nn.Conv2d(2, 3, 3, padding=1, padding_mode="circular").double()
    x = torch.randn(1, 2, 5, 24, dtype=torch.double, requires_grad=True)
    weight = torch.randn(1, 3, 5, 24, dtype=torch.double)

    whole = torch.autograd.grad((conv(x) * weight).sum(), [x, conv.weight])
    y = tiled(conv, x, list(conv.parameters()), tiles=4, halo=1)
    tiles = torch.autograd.grad((y * weight).sum(), [x, conv.weight])

    assert torch.allclose(y, conv(x))
    assert all(torch.allclose(a, b) for a, b in zip(whole, tiles, strict=True))


def test_tiled_single() -> None:
    r"""Determines if a single tile is the function itself."""

    x = torch.randn(1, 2, 4, 8)

    assert torch.equal(tiled(torch.nn.Identity(), x, [], tiles=1, halo=0), x)


def test_decoder_tiles() -> None:
    r"""Determines if a decoder gives the same fields and gradients with its last levels and its head in tiles."""

    torch.manual_seed(0)
    whole = Decoder("wind_asc", 8, head_factor=2, **CONFIG)
    tiles = Decoder("wind_asc", 8, head_factor=2, **CONFIG, **TILES)
    tiles.load_state_dict(whole.state_dict())
    z = torch.randn(1, 8, *whole.latent_shape)

    outputs, grads = [], []
    for decoder in (whole, tiles):
        x = decoder(z)
        x.square().mean().backward()
        outputs.append(x)
        grads.append([
            decoder.head.ffn[0].conv.weight.grad,
            decoder.decoder.in_proj.conv.weight.grad,
        ])

    assert torch.allclose(outputs[0], outputs[1], atol=1e-5)
    for a, b in zip(*grads, strict=True):
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-7)


@pytest.mark.integration
def test_encoder_tiles() -> None:
    r"""Determines if an encoder gives the same latents with its first levels in tiles."""

    torch.manual_seed(0)
    whole = Encoder("wind_asc", 8, **CONFIG)
    tiles = Encoder("wind_asc", 8, **CONFIG, **TILES)
    tiles.load_state_dict(whole.state_dict())
    x = torch.randn(1, 2, *[n * s for n, s in zip(whole.shape, whole.encoder.scale, strict=True)])

    assert torch.allclose(whole(x), tiles(x), atol=1e-5)
