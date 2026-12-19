r"""Tests for heimdall/diagnostics.py."""

import numpy as np
import torch

from pathlib import Path

from heimdall.diagnostics import (
    REGIONS,
    coordinates,
    merge,
    pad_frames,
    region_weights,
    rmse,
    scores,
    thin,
)


def test_region_weights_typical() -> None:
    r"""Determines if a cell weighs the cosine of its latitude inside a region, a region crossing 180° included."""

    lat, lon = torch.tensor([-60.0, 0.0, 60.0]), torch.tensor([-170.0, -45.0, 0.0, 160.0])
    weights = region_weights(lat, lon)
    names = list(REGIONS)

    assert weights.shape == (len(REGIONS), 3, 4)
    assert torch.allclose(weights[names.index("global")][:, 0], torch.tensor([0.5, 1.0, 0.5]))
    assert weights[names.index("tropics")].sum(dim=1).tolist() == [0.0, 4.0, 0.0]
    assert weights[names.index("equatorial pacific")][1].tolist() == [1.0, 0.0, 0.0, 1.0]


def test_scores_typical() -> None:
    r"""Determines if the sums give the bias and the RMSE of each variable and level over the points with a value."""

    weights = torch.ones(1, 2, 3)
    error = torch.tensor([1.0, 3.0]).view(2, 1, 1, 1).expand(2, 4, 2, 3).clone()
    mask = torch.ones(2, 4, 2, 3, dtype=torch.bool)
    mask[:, :, 0, 0] = False
    error[:, :, 0, 0] = 100.0

    sums = scores(error, mask, weights)

    assert sums.shape == (3, 1, 2, 4)
    assert torch.allclose(sums[0], torch.full((1, 2, 4), 5.0))
    assert torch.allclose(rmse(sums)[0, :, 0], torch.tensor([1.0, 3.0]))
    assert torch.allclose((sums[1] / sums[0])[0, :, 0], torch.tensor([1.0, 3.0]))


def test_scores_surface() -> None:
    r"""Determines if surface fields get a single level, and a region without value a RMSE of NaN."""

    sums = scores(torch.ones(2, 2, 3), torch.zeros(2, 2, 3, dtype=torch.bool), torch.ones(1, 2, 3))

    assert sums.shape == (3, 1, 2, 1)
    assert np.isnan(rmse(sums.numpy())).all()


def test_thin_typical() -> None:
    r"""Determines if the fields keep about the asked number of longitudes, by the same step on both axes."""

    assert thin(torch.zeros(2, 2016, 4320)).shape == (2, 504, 1080)
    assert thin(torch.zeros(504, 1080)).shape == (504, 1080)


def test_coordinates_typical() -> None:
    r"""Determines if the cells of a coarsened grid are centered between the edges of its extent."""

    lat, lon = coordinates("glorys", 4)

    assert lat.shape == (504,) and lon.shape == (1080,)
    assert (
        abs(lon[0] + 180.0417 - 360 / 1080 / 2) < 1e-3
        and abs(lat[-1] - 90.0417 + 168 / 504 / 2) < 1e-3
    )


def test_merge_typical(tmp_path: Path) -> None:
    r"""Determines if the files of the tasks are concatenated along their first axis, in the order of their names."""

    np.savez(tmp_path / "0001.npz", a=np.ones((2, 3)))
    np.savez(tmp_path / "0000.npz", a=np.zeros((1, 3)))

    arrays = merge(list(tmp_path.glob("*.npz")))

    assert arrays["a"].shape == (3, 3) and arrays["a"][:, 0].tolist() == [0.0, 1.0, 1.0]


def test_pad_frames_typical() -> None:
    r"""Determines if frames of different sizes are padded in white to the largest one."""

    frames = pad_frames([np.zeros((2, 3, 3), dtype=np.uint8), np.zeros((4, 2, 3), dtype=np.uint8)])

    assert [frame.shape for frame in frames] == [(4, 3, 3), (4, 3, 3)]
    assert frames[0][3, 0, 0] == 255 and frames[1][0, 2, 0] == 255
