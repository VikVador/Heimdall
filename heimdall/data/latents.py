r"""Dataset of the latents: windows of GLORYS states with the surface observations of their central days."""

__all__ = [
    "LatentDataset",
    "get_latent_datasets",
    "get_ocean_fraction",
]

import numpy as np
import torch
import xarray as xr

from collections.abc import Sequence
from torch import Tensor
from torch.utils.data import Dataset

from heimdall.config import PATH_LATENTS
from heimdall.data.weights import get_weights_mask


class LatentDataset(Dataset):
    r"""Creates a dataset of windows of latent GLORYS states, with the latent observations of their block of days.

    Arguments:
        latents  : Folder of the latents of each modality in PATH_LATENTS (run / checkpoint of its autoencoder),
                   'glorys' for the states and every other key for an observation product given with the block.
        split    : Split of the latents, 'training', 'validation' or 'test'.
        block    : Number of consecutive days to predict, B in GiBBS.
        blanket  : Number of known states on each side of the block, C in GiBBS.
        period   : First and last dates 'YYYY-MM-DD' of the windows, every day of the split if None.
        coverage : Whether to append the coverage of each observation product to its channels or not.
    """

    def __init__(
        self,
        latents: dict[str, str],
        split: str = "training",
        block: int = 5,
        blanket: int = 1,
        period: Sequence[str] | None = None,
        coverage: bool = False,
    ) -> None:
        super().__init__()

        # Security
        assert "glorys" in latents, "ERROR - latents must give the folder of the states, 'glorys'."
        assert split in ("training", "validation", "test"), (
            f"ERROR - split must be 'training', 'validation' or 'test', got {split}."
        )
        assert block > 0, f"ERROR - block must be positive, got {block}."
        assert blanket >= 0, f"ERROR - blanket must be non-negative, got {blanket}."
        assert period is None or len(period) == 2, (
            f"ERROR - period is (first, last) date, got {period}."
        )

        self.paths = {modality: PATH_LATENTS / folder for modality, folder in latents.items()}
        self.split = split
        self.block = block
        self.blanket = blanket
        self.observations = [modality for modality in latents if modality != "glorys"]
        self.coverage = coverage
        self.stores = None
        self.shapes = {}

        # The mean and std of each channel come from the training split, the same for every split
        self.statistics = {
            modality: xr.open_zarr(path / "statistics.zarr", chunks=None).latents.values.astype(
                np.float32
            )
            for modality, path in self.paths.items()
        }

        # Every day of GLORYS is a state, while an observation product misses some days (gaps, SSS before 2010)
        self.dates = self.days("glorys")
        self.indices = {
            modality: {d: i for i, d in enumerate(self.days(modality))}
            for modality in self.observations
        }

        # A window needs consecutive days, GLORYS having no missing day in a split
        days = np.array(self.dates, dtype="datetime64[D]")
        size = self.block + 2 * self.blanket
        consecutive = np.diff(days) == np.timedelta64(1, "D")
        self.starts = [
            i for i in range(len(days) - size + 1) if consecutive[i : i + size - 1].all()
        ]

        # Every day of a window lies in the period
        if period is not None:
            first, last = np.datetime64(period[0], "D"), np.datetime64(period[1], "D")
            self.starts = [
                i for i in self.starts if days[i] >= first and days[i + size - 1] <= last
            ]

        # Security
        assert len(self.starts) > 0, (
            f"ERROR - No window of {size} consecutive days in the {split} latents."
        )

    def days(self, modality: str) -> list[str]:
        r"""Read the dates of the latents of a modality in the split.

        Arguments:
            modality : Name of the modality, a key of the folders of the latents.

        Returns:
            dates : Date strings 'YYYY-MM-DD' of the encoded days.
        """

        store = xr.open_zarr(self.paths[modality] / f"{self.split}.zarr", chunks=None)

        # Security
        assert store.encoded.all(), (
            f"ERROR - Days of the {self.split} latents of {modality} are not encoded yet."
        )

        # The shape of a day of latents, to build the tokenizers of the processor
        self.shapes[modality] = tuple(store.latents.shape[1:])

        return [str(t)[:10] for t in store.time.values]

    def __getstate__(self) -> dict:
        r"""Return the state of the dataset sent to a worker, without the opened stores."""
        return self.__dict__ | {"stores": None, "coverages": None}

    def __len__(self) -> int:
        r"""Return the number of windows of the split."""
        return len(self.starts)

    def __getitem__(
        self, idx: int
    ) -> tuple[Tensor, dict[str, Tensor], dict[str, Tensor], list[str]]:
        r"""Return a window of standardized latents: the states of all its days, the observations of its block.

        Arguments:
            idx : Index of the window.

        Returns:
            x         : States of the window (C + B + C, C_z, Z', Y', X'), the block in the middle.
            y         : Observations of the days of the block, (B, C_z, Y', X') per product, 0 on a missing day,
                        followed by their coverage (B, C_z + 1, Y', X') with coverage.
            available : Days of the block observed by each product, boolean (B,) per product.
            dates     : Date strings 'YYYY-MM-DD' of the window (C + B + C,).
        """

        # Each worker opens the stores at its first sample
        if self.stores is None:
            stores = {
                modality: xr.open_zarr(path / f"{self.split}.zarr", chunks=None)
                for modality, path in self.paths.items()
            }
            self.stores = {modality: store.latents for modality, store in stores.items()}
            if self.coverage:
                self.coverages = {m: stores[m].coverage for m in self.observations}

        start = self.starts[idx]
        dates = self.dates[start : start + self.block + 2 * self.blanket]
        x = self.standardize("glorys", self.stores["glorys"][start : start + len(dates)].values)

        y, available = {}, {}
        for modality in self.observations:
            days = [
                self.indices[modality].get(d)
                for d in dates[self.blanket : self.blanket + self.block]
            ]
            shape = self.stores[modality].shape[1:]
            fields = [
                np.zeros(shape, dtype=np.float32) if i is None else self.stores[modality][i].values
                for i in days
            ]
            z = self.standardize(modality, np.stack(fields))

            # The fraction of each latent cell observed that day, 0 on a missing day
            if self.coverage:
                covered = [
                    np.zeros(shape[1:], dtype=np.float32)
                    if i is None
                    else self.coverages[modality][i].values.astype(np.float32)
                    for i in days
                ]
                z = torch.cat([z, torch.from_numpy(np.stack(covered))[:, None]], dim=1)

            y[modality] = torch.where(
                torch.tensor([i is not None for i in days]).view(-1, *[1] * len(shape)),
                z,
                0.0,
            )
            available[modality] = torch.tensor([i is not None for i in days])

        return x, y, available, dates

    def standardize(self, modality: str, z: np.ndarray) -> Tensor:
        r"""Standardize latents with the mean and std of each channel over the training split.

        Arguments:
            modality : Name of the modality, a key of the folders of the latents.
            z        : Latents (T, C_z, ...) in float16.

        Returns:
            z : Standardized latents (T, C_z, ...) in float32.
        """

        mean, std = self.statistics[modality]
        shape = (1, -1) + (1,) * (z.ndim - 2)

        return torch.from_numpy((z.astype(np.float32) - mean.reshape(shape)) / std.reshape(shape))


def get_latent_datasets(
    latents: dict[str, str],
    block: int = 5,
    blanket: int = 1,
    period_training: Sequence[str] | None = None,
    coverage: bool = False,
) -> tuple[LatentDataset, LatentDataset]:
    r"""Create the training and validation datasets of the latents.

    Arguments:
        latents         : Folder of the latents of each modality in PATH_LATENTS, 'glorys' and the observations.
        block           : Number of consecutive days to predict, B in GiBBS.
        blanket         : Number of known states on each side of the block, C in GiBBS.
        period_training : First and last dates 'YYYY-MM-DD' of the training windows, the whole split if None.
        coverage        : Whether to append the coverage of each observation product to its channels or not.

    Returns:
        train : Training dataset
        val   : Validation dataset
    """

    kwargs: dict = {"latents": latents, "block": block, "blanket": blanket, "coverage": coverage}

    return (
        LatentDataset(split="training", **kwargs, period=period_training),
        LatentDataset(split="validation", **kwargs),
    )


def get_ocean_fraction(shape: Sequence[int]) -> Tensor:
    r"""Compute the fraction of ocean of each cell of the latent grid of GLORYS, from its land/sea mask.

    Arguments:
        shape : Shape of the latent grid (Z', Y', X'), dividing the grid of the mask exactly.

    Returns:
        ocean : Fraction of the points of each latent cell that are ocean (Z', Y', X'), in [0, 1].
    """

    mask = get_weights_mask("glorys")

    # Security
    assert all(n % m == 0 for n, m in zip(mask.shape[1:], shape, strict=True)), (
        f"ERROR - The latent grid {tuple(shape)} does not divide the mask {tuple(mask.shape[1:])}."
    )

    kernel = [n // m for n, m in zip(mask.shape[1:], shape, strict=True)]

    return torch.nn.functional.avg_pool3d(mask, kernel)[0]
