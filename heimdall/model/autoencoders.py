r"""Autoencoders of the modalities, an encoder and a decoder trained together to reconstruct the fields."""

__all__ = [
    "AutoEncoder",
    "loss_masked",
]

import torch
import torch.nn as nn

from torch import Tensor
from typing import Any

from heimdall.model.decoders import Decoder
from heimdall.model.encoders import Encoder


class AutoEncoder(nn.Module):
    r"""Creates the autoencoder of a modality, from its standardized fields to their latent grids and back.

    Arguments:
        encoder : Keyword arguments of the Encoder (modality, lat_channels, coarsening, architecture, ...).
        decoder : Keyword arguments of the Decoder (modality, lat_channels, coarsening, architecture, ...).
    """

    def __init__(self, encoder: dict[str, Any], decoder: dict[str, Any]) -> None:
        super().__init__()

        # Security
        same = all(
            encoder[key] == decoder[key] for key in ("modality", "lat_channels", "coarsening")
        )
        assert same, (
            "ERROR - The encoder and the decoder must share their modality, latent channels and coarsening."
        )

        self.encoder = Encoder(**encoder)
        self.decoder = Decoder(**decoder)
        self.modality = self.encoder.modality
        self.lat_channels = self.encoder.lat_channels
        self.shape = self.decoder.shape

        # The decoder reads the latents standardized channel by channel, with fixed statistics (those of the latents the
        # decoder was trained on, or 0 and 1), so that a trained decoder keeps its inputs when trained with its encoder
        self.register_buffer("latent_mean", torch.zeros(self.lat_channels))
        self.register_buffer("latent_std", torch.ones(self.lat_channels))

        # Security
        valid = list(self.encoder.shape) == list(self.decoder.latent_shape)
        assert valid, (
            f"ERROR - The encoder gives latents {self.encoder.shape}, the decoder expects {self.decoder.latent_shape}."
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        r"""Encode fields into latent grids, then decode them.

        Arguments:
            x : Standardized fields (B, C, [Z,] Y, X).

        Returns:
            x_hat : Reconstructed fields (B, C, [Z,] Y, X).
            z     : Latent grids (B, C_z, [Z',] Y', X').
        """

        z = self.encoder(x)

        return self.decode(z), z

    def decode(self, z: Tensor) -> Tensor:
        r"""Decode latent grids, as given by the encoder.

        Arguments:
            z : Latent grids (B, C_z, [Z',] Y', X').

        Returns:
            x_hat : Reconstructed fields (B, C, [Z,] Y, X).
        """

        shape = (1, -1) + (1,) * (z.dim() - 2)

        return self.decoder((z - self.latent_mean.view(shape)) / self.latent_std.view(shape))


def loss_masked(x: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    r"""Compute the mean squared error over the points with a value, every point weighing the same.

    Arguments:
        x      : Reconstructed fields (B, C, [Z,] Y, X).
        target : True fields (B, C, [Z,] Y, X).
        mask   : Points with a value (sea, observed that day), boolean of the shape of x.

    Returns:
        loss : Mean squared error over the points of the mask.
    """

    # The error is set to 0 outside the mask in place and summed by a norm, and the mask is counted by pieces (a count
    # copies it as integers of 64 bits): at full resolution, each array avoided is worth several GB
    error = (x - target).masked_fill_(~mask, 0.0)
    count = sum(piece.count_nonzero() for piece in mask.flatten().split(2**24))

    return torch.linalg.vector_norm(error).square() / count.clamp(min=1)
