r"""Deterministic encoders of the GLORYS states and of the surface observations into latent grids."""

__all__ = [
    "Encoder",
]

import math
import torch
import torch.nn as nn

from shaggy.models.cae import ConvEncoder
from torch import Tensor
from typing import Any

from heimdall.data import DATASET_PADDING, DATASET_REGION, DATASET_SHAPES, DATASET_VARIABLES
from heimdall.data.tools import coarsened_shape
from heimdall.data.weights import get_weights_mesh
from heimdall.model.tiles import tiled


def get_domain(modality: str) -> dict[str, list[int] | int]:
    r"""Return the domain of a modality, its region and padding as plain values (saved with the encoder).

    Arguments:
        modality : Name of the modality, a key of DATASET_VARIABLES.

    Returns:
        domain : Indices [start, stop] of each axis of DATASET_REGION, and the padding of DATASET_PADDING.
    """

    region = {axis: [s.start, s.stop] for axis, s in DATASET_REGION[modality].items()}
    return {**region, "padding": DATASET_PADDING[modality]}


class Encoder(nn.Module):
    r"""Creates the deterministic encoder of a modality, its fields stacked with the mesh of its grid.

    Arguments:
        modality     : Name of the modality, a key of DATASET_VARIABLES.
        lat_channels : Number of latent channels C_z.
        coarsening   : Number of points averaged along the latitude and along the longitude (1 keeps the grid).
        domain       : Domain the encoder was trained on (from its saved configuration), None for a new encoder.
        tiles        : Number of tiles along the longitude for the first levels, 1 for the whole grid at once.
        tiles_levels : Number of first levels evaluated tile by tile.
        tiles_halo   : Number of columns of the fields read on each side of a tile, the reach of these levels.
        config       : Keyword arguments of the ConvEncoder (hid_channels, stride, ...).
    """

    def __init__(
        self,
        modality: str,
        lat_channels: int,
        coarsening: int = 1,
        domain: dict[str, Any] | None = None,
        tiles: int = 1,
        tiles_levels: int = 1,
        tiles_halo: int = 0,
        **config: Any,
    ) -> None:
        super().__init__()

        # The static inputs are rebuilt from DATASET_REGION and DATASET_PADDING, so the domain must not have changed
        valid = domain is None or dict(domain) == get_domain(modality)
        assert valid, (
            f"ERROR - Encoder trained on {domain}, the domain of {modality} is now {get_domain(modality)}."
        )

        self.modality = modality
        self.lat_channels = lat_channels
        self.coarsening = coarsening
        self.domain = get_domain(modality)
        self.tiles, self.tiles_levels, self.tiles_halo = tiles, tiles_levels, tiles_halo

        # The sin/cos mesh is rebuilt at loading (not saved)
        static = get_weights_mesh(modality, coarsening)
        self.register_buffer("static", static, persistent=False)

        # The inputs are the fields only, the network finding by itself the points without value (zeros), and
        # no date: two identical states on two dates must have the same latent for the GME (the date conditions
        # the processor instead)
        in_channels = len(DATASET_VARIABLES[modality])

        # The encoder is deterministic, without modulation of the normalization layers, nor pointwise mixing of
        # the inputs, the first convolution already projecting them on its channels
        shape = coarsened_shape(DATASET_SHAPES[modality], coarsening)
        self.encoder = ConvEncoder(
            in_channels + len(static),
            lat_channels,
            mix_channels=None,
            spatial=len(shape),
            mod_features=None,
            **config,
        )

        # Each spatial dimension of the latent grid is divided by the scale of the encoder
        self.shape = [n // s for n, s in zip(shape, self.encoder.scale, strict=True)]
        self.tokens = math.prod(self.shape)

    def forward(self, x: Tensor) -> Tensor:
        r"""Encode fields into latent grids.

        Arguments:
            x : Fields (B, C, [Z,] Y, X).

        Returns:
            z : Latent grids (B, C_z, [Z',] Y', X').
        """

        # The mesh takes the type of the fields, half the memory when they come in bfloat16 (full resolution)
        static = self.static.to(x.dtype).expand(len(x), *self.static.shape)

        x = torch.cat([x, static], dim=1)
        if self.tiles == 1:
            return self.encoder(x)

        # The first levels hold most of the activations: they are evaluated tile by tile along the longitude, each
        # level being its blocks, then a normalization and a downsampling towards the next one
        encoder, split = self.encoder, 3 * self.tiles_levels - 2
        first = lambda v: encoder.descent[:split](encoder.in_proj(encoder.patch(encoder.mix(v))))
        modules = (encoder.mix, encoder.in_proj, encoder.descent[:split])
        trained = [p for m in modules for p in m.parameters() if p.requires_grad]
        x = encoder.descent[split:](tiled(first, x, trained, self.tiles, self.tiles_halo))

        return encoder.out_proj(encoder.out_norm(x))
