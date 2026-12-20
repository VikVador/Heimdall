r"""Fake observations: the surface of GLORYS with the error of a satellite product, complete or with real gaps."""

__all__ = [
    "add_noise",
    "nearest_points",
    "observed_points",
    "pack",
]

import numpy as np
import xarray as xr

from heimdall.data.tools import decode


def add_noise(x: np.ndarray, mean: float, std: float, seed: list[int] | None) -> np.ndarray:
    r"""Add a Gaussian error to a field, independent from one point to the next.

    Arguments:
        x    : True field (Y, X), NaN where there is no value.
        mean : Mean of the error, observation minus truth.
        std  : Standard deviation of the error.
        seed : Integers identifying the field (day, variable, style), the same field always getting the same error,
               or None for a new error at each call.

    Returns:
        x : Field with its error (Y, X), in float32.
    """

    noise = np.random.default_rng(seed).standard_normal(x.shape, dtype=np.float32)

    return x + np.float32(mean) + np.float32(std) * noise


def nearest_points(
    source: xr.Dataset, target: xr.Dataset
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Find the closest point of a regular source grid for each point of a target grid, periodic in longitude.

    Arguments:
        source : Dataset of the source grid, with its latitude and longitude.
        target : Dataset of the target grid, with its latitude and longitude.

    Returns:
        rows    : Index of the closest source latitude of each target latitude (Y,).
        columns : Index of the closest source longitude of each target longitude (X,).
        inside  : Target latitudes within the source grid (Y,), the others having no source point.
    """

    lat, lon = (
        source.latitude.values.astype(np.float64),
        source.longitude.values.astype(np.float64),
    )
    step_lat, step_lon = lat[1] - lat[0], lon[1] - lon[0]

    rows = np.rint((target.latitude.values - lat[0]) / step_lat).astype(int)
    columns = np.rint((target.longitude.values - lon[0]) / step_lon).astype(int) % len(lon)
    inside = (rows >= 0) & (rows < len(lat))

    return np.clip(rows, 0, len(lat) - 1), columns, inside


def observed_points(
    products: list[xr.Dataset],
    points: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    date: str,
    seed: list[int],
    attempts: int = 16,
) -> tuple[np.ndarray, str]:
    r"""Find the target points observed on a day by real products, their gaps being those of the fake observation.

    Arguments:
        products : Stores of the real products (e.g. both passes of the salinity), opened with open_zarr.
        points   : Closest point of each product for the target grid, from nearest_points.
        date     : Date string 'YYYY-MM-DD'.
        seed     : Integers identifying the field, for the day drawn when the products have no observation.
        attempts : Number of days drawn before giving up.

    Returns:
        observed : Target points observed by at least one product, boolean (Y, X).
        date     : Date whose gaps were taken.
    """

    def union(day: str) -> np.ndarray | None:
        r"""Merge the points observed by every product on a day, None if no product has this day."""

        observed = None
        for product, (rows, columns, inside) in zip(products, points, strict=True):
            if np.datetime64(day) not in product.time.values:
                continue
            fields = [
                np.isfinite(decode(v))
                for v in product.sel(time=day).data_vars.values()
                if v.ndim == 2
            ]
            mask = np.logical_or.reduce(fields)[np.ix_(rows, columns)] & inside[:, None]
            observed = mask if observed is None else observed | mask

        return observed

    observed = union(date)
    if observed is not None and observed.any():
        return observed, date

    # Without any observation (e.g. the salinity before 2010), the gaps of the same day of another year are taken
    times = (
        np.unique(np.concatenate([p.time.values for p in products]))
        .astype("datetime64[D]")
        .astype(str)
    )
    same = [
        t for t in times if t[5:] == (date[5:] if date[5:] != "02-29" else "02-28") and t != date
    ]
    rng = np.random.default_rng(seed)
    for _ in range(attempts):
        day = str(rng.choice(same))
        observed = union(day)
        if observed is not None and observed.any():
            return observed, day

    raise ValueError(f"ERROR - No observed day found for {date} after {attempts} attempts.")


def pack(x: np.ndarray, scale: float, offset: float, fill: int = -32767) -> np.ndarray:
    r"""Pack a field into int16 as the stores of Copernicus, read back by decode.

    Arguments:
        x      : Field in float32, NaN where there is no value.
        scale  : Scale factor of the packed values.
        offset : Offset of the packed values.
        fill   : Packed value of the points without value.

    Returns:
        packed : Field in int16, clipped to its range.
    """

    packed = np.clip(np.rint((x - offset) / scale), -32766, 32767)

    return np.where(np.isfinite(x), packed, fill).astype(np.int16)
