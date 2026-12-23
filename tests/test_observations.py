r"""Tests for heimdall/data/observations.py."""

import numpy as np
import xarray as xr

from heimdall.data.observations import add_noise, nearest_points, observed_points, pack


def grid(lat: np.ndarray, lon: np.ndarray, **variables: np.ndarray) -> xr.Dataset:
    r"""Build a dataset on a regular grid, its variables having the dimensions (time, latitude, longitude)."""

    coords = {"latitude": lat, "longitude": lon}
    if variables:
        days = len(next(iter(variables.values())))
        coords["time"] = np.arange("2012-08-01", days, dtype="datetime64[D]").astype(
            "datetime64[ns]"
        )
    dims = ["time", "latitude", "longitude"]

    return xr.Dataset({k: (dims, v) for k, v in variables.items()}, coords=coords)


def test_add_noise_typical() -> None:
    r"""Determines if the error has the asked mean and std, the same seed giving the same error."""

    x = np.zeros((256, 256), dtype=np.float32)
    noisy = add_noise(x, mean=-0.5, std=2.0, seed=[20120801, 0, 0])

    assert noisy.dtype == np.float32
    assert abs(noisy.mean() + 0.5) < 0.05 and abs(noisy.std() - 2.0) < 0.05
    assert np.array_equal(noisy, add_noise(x, -0.5, 2.0, [20120801, 0, 0]))
    assert not np.array_equal(noisy, add_noise(x, -0.5, 2.0, [20120801, 1, 0]))


def test_add_noise_missing() -> None:
    r"""Determines if the points without value stay without value."""

    x = np.array([[1.0, np.nan]], dtype=np.float32)

    assert np.isnan(add_noise(x, 0.0, 1.0, [0])[0, 1])


def test_nearest_points_typical() -> None:
    r"""Determines if each target point finds its closest source point, the longitude being periodic."""

    source = grid(np.array([-10.0, 0.0, 10.0]), np.array([-180.0, -90.0, 0.0, 90.0]))
    target = grid(np.array([-30.0, -4.0, 6.0]), np.array([-170.0, 50.0, 170.0]))

    rows, columns, inside = nearest_points(source, target)

    assert rows.tolist() == [0, 1, 2] and inside.tolist() == [False, True, True]
    assert columns.tolist() == [0, 3, 0]


def test_observed_points_typical() -> None:
    r"""Determines if the points observed by any product are kept, another day being taken for a day without any."""

    lat, lon = np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])
    first = np.full((2, 2, 3), np.nan, dtype=np.float32)
    second = np.full((2, 2, 3), np.nan, dtype=np.float32)
    first[0, 0, 0], second[0, 1, 2] = 1.0, 1.0
    products = [grid(lat, lon, sst=first), grid(lat, lon, sst=second)]
    points = [nearest_points(p, products[0]) for p in products]

    observed, day = observed_points(products, points, "2012-08-01", seed=[0])

    assert day == "2012-08-01"
    assert observed.tolist() == [[True, False, False], [False, False, True]]


def test_pack_typical() -> None:
    r"""Determines if a packed field is read back within half a step, the missing points being the fill value."""

    x = np.array([0.0, 1.2345, np.nan, 1e9], dtype=np.float32)
    packed = pack(x, scale=0.001, offset=0.5)

    assert packed.dtype == np.int16
    assert packed[2] == -32767 and packed[3] == 32767
    assert abs(packed[1] * 0.001 + 0.5 - 1.2345) <= 0.0005
