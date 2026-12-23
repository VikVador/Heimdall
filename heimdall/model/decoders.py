r"""Decoders of the latent grids back to the fields of a modality, the mirror of its encoder."""

__all__ = [
    "Decoder",
]

import torch.nn as nn

from shaggy.layers import ResidualBlock
from shaggy.models.cae import ConvDecoder
from torch import Tensor
from typing import Any

from heimdall.data import DATASET_SHAPES, DATASET_VARIABLES
from heimdall.data.tools import coarsened_shape
from heimdall.model.tiles import tiled


class Decoder(nn.Module):
    r"""Creates the decoder of a modality, from its standardized latent grids to its standardized fields.

    Arguments:
        modality     : Name of the modality, a key of DATASET_VARIABLES.
        lat_channels : Number of latent channels C_z.
        coarsening   : Number of points averaged along the latitude and along the longitude by the encoder.
        head_factor  : Channel expansion of a residual block added on the decoded fields, None for no block.
        tiles        : Number of tiles along the longitude for the last levels, 1 for the whole grid at once.
        tiles_levels : Number of last levels evaluated tile by tile, with the block added on the fields.
        tiles_halo   : Number of columns of the fields read on each side of a tile, the reach of these levels.
        config       : Keyword arguments of the ConvDecoder (hid_channels, hid_blocks, stride, ...).
    """

    def __init__(
        self,
        modality: str,
        lat_channels: int,
        coarsening: int = 1,
        head_factor: int | None = None,
        tiles: int = 1,
        tiles_levels: int = 1,
        tiles_halo: int = 0,
        **config: Any,
    ) -> None:
        super().__init__()

        self.modality = modality
        self.lat_channels = lat_channels
        self.coarsening = coarsening
        self.tiles, self.tiles_levels, self.tiles_halo = tiles, tiles_levels, tiles_halo
        self.shape = list(coarsened_shape(DATASET_SHAPES[modality], coarsening))

        # The decoder outputs the fields only, the points without value being masked in the loss
        self.decoder = ConvDecoder(
            lat_channels,
            len(DATASET_VARIABLES[modality]),
            mod_features=None,
            spatial=len(self.shape),
            **config,
        )

        # A residual block on the fields themselves, close to the identity at first: it can be trained on top of a
        # frozen decoder, without keeping the activations of the decoder
        self.head = None
        if head_factor is not None:
            self.head = ResidualBlock(
                len(DATASET_VARIABLES[modality]),
                ffn_factor=head_factor,
                spatial=len(self.shape),
                checkpointing=config.get("checkpointing", False),
                kernel_size=config.get("kernel_size", 3),
                periodic=config.get("periodic", ()),
            )

        # Security
        self.latent_shape = [n // s for n, s in zip(self.shape, self.decoder.scale, strict=True)]
        valid = all(n % s == 0 for n, s in zip(self.shape, self.decoder.scale, strict=True))
        assert valid, (
            f"ERROR - The grid {self.shape} is not a multiple of the scale {self.decoder.scale}."
        )

    def forward(self, z: Tensor) -> Tensor:
        r"""Decode latent grids into fields.

        Arguments:
            z : Standardized latent grids (B, C_z, [Z',] Y', X').

        Returns:
            x : Standardized fields (B, C, [Z,] Y, X).
        """

        decoder = self.decoder
        head = nn.Identity() if self.head is None else self.head
        if self.tiles == 1:
            return head(decoder(z))

        # The last levels hold most of the activations: they are evaluated tile by tile along the longitude, each
        # level being its blocks, followed by a normalization and an upsampling towards the next one
        split = len(decoder.ascent) - 3 * self.tiles_levels + 2
        last = lambda v: head(
            decoder.unpatch(decoder.out_proj(decoder.out_norm(decoder.ascent[split:](v))))
        )
        modules = (decoder.ascent[split:], decoder.out_proj, head)
        trained = [p for m in modules for p in m.parameters() if p.requires_grad]
        x = decoder.ascent[:split](decoder.in_proj(z))

        return tiled(last, x, trained, self.tiles, self.tiles_halo * x.shape[-1] // self.shape[-1])
