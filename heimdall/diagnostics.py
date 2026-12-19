r"""Diagnostics shared by the autoencoders and the processors: regions, scores summed day by day, profiles."""

__all__ = [
    "NAMES",
    "REGIONS",
    "coordinates",
    "fix_colors",
    "merge",
    "pad_frames",
    "plot_profiles",
    "plot_regions",
    "region_weights",
    "rmse",
    "scores",
    "thin",
]

import math
import matplotlib.pyplot as plt
import numpy as np
import torch

from collections.abc import Sequence
from matplotlib.collections import QuadMesh
from pathlib import Path
from torch import Tensor

from heimdall.data import DATASET_EXTENT, DATASET_SHAPES
from heimdall.data.tools import coarsened_shape

# fmt: off
#
# ----- Regions of the scores, as boxes: southern, northern, western and eastern edges [°], the west beyond the east
# crossing 180° (the oceans are boxes too, a few of their cells lying in a neighbouring sea)
#
REGIONS = {
    "global"             : (-90.0,  90.0, -180.0,  180.0),
    "north atlantic"     : (  0.0,  66.0,  -80.0,    0.0),
    "south atlantic"     : (-45.0,   0.0,  -65.0,   20.0),
    "north pacific"      : (  0.0,  66.0,  120.0, -100.0),
    "south pacific"      : (-45.0,   0.0,  150.0,  -70.0),
    "indian"             : (-45.0,  25.0,   20.0,  120.0),
    "southern ocean"     : (-90.0, -45.0, -180.0,  180.0),
    "arctic"             : ( 66.0,  90.0, -180.0,  180.0),
    "tropics"            : (-20.0,  20.0, -180.0,  180.0),
    "equatorial pacific" : ( -5.0,   5.0,  150.0,  -90.0),
    "gulf stream"        : ( 30.0,  48.0,  -80.0,  -40.0),
    "kuroshio"           : ( 28.0,  44.0,  130.0,  170.0),
    "agulhas"            : (-45.0, -30.0,   10.0,   40.0),
}

# ----- Names of the variables in the figures of albus
#
NAMES = {
    "thetao" : "temperature",
    "so"     : "salinity",
    "uo"     : "velocity_x",
    "vo"     : "velocity_y",
}
# fmt: on


def coordinates(modality: str, coarsening: int = 1) -> tuple[Tensor, Tensor]:
    r"""Compute the latitudes and longitudes of the cells of the grid of a modality, from its extent.

    Arguments:
        modality   : Name of the modality, a key of DATASET_VARIABLES.
        coarsening : Number of points averaged along the latitude and along the longitude.

    Returns:
        lat : Latitudes of the cell centers (Y,) [°].
        lon : Longitudes of the cell centers (X,) [°].
    """

    south, north, west, east = DATASET_EXTENT[modality]
    rows, columns = coarsened_shape(DATASET_SHAPES[modality], coarsening)[-2:]

    return (
        south + (torch.arange(rows) + 0.5) * (north - south) / rows,
        west + (torch.arange(columns) + 0.5) * (east - west) / columns,
    )


def region_weights(lat: Tensor, lon: Tensor) -> Tensor:
    r"""Compute the weight of each cell in each region: the cosine of its latitude inside, 0 outside.

    Arguments:
        lat : Latitudes of the cell centers (Y,) [°].
        lon : Longitudes of the cell centers (X,) [°].

    Returns:
        weights : Weight of each cell in each region of REGIONS (R, Y, X).
    """

    weights = []
    lon = (lon + 180.0) % 360.0 - 180.0
    for south, north, west, east in REGIONS.values():
        inside_lat = (lat >= south) & (lat <= north)
        inside_lon = (
            (lon >= west) & (lon <= east) if west < east else (lon >= west) | (lon <= east)
        )
        weights.append((torch.deg2rad(lat).cos() * inside_lat)[:, None] * inside_lon[None, :])

    return torch.stack(weights)


def scores(error: Tensor, mask: Tensor, weights: Tensor) -> Tensor:
    r"""Sum an error over each region, per variable and level: its weight, its sum and its sum of squares.

    The sums of several days add up, the bias being sum / weight and the RMSE the root of squares / weight.

    Arguments:
        error   : Error of each point (C, [Z,] Y, X).
        mask    : Points with a value, boolean of the shape of the error.
        weights : Weight of each cell in each region (R, Y, X), from region_weights.

    Returns:
        sums : Weight, sum and sum of squares of the error (3, R, C, Z), Z being 1 for surface fields.
    """

    if error.dim() == 3:
        error, mask = error[:, None], mask[:, None]

    mask = mask.to(weights.dtype)
    error = torch.where(mask > 0, error, 0.0).to(weights.dtype)
    terms = (mask, error, error.square())

    return torch.stack([torch.einsum("ryx,czyx->rcz", weights, term) for term in terms])


def rmse(sums: Tensor | np.ndarray) -> Tensor | np.ndarray:
    r"""Compute the root mean squared error from the sums of scores, NaN where nothing was summed.

    Arguments:
        sums : Weight, sum and sum of squares of the error (3, ...).

    Returns:
        rmse : Root mean squared error (...).
    """

    return (sums[2] / np.where(sums[0] > 0, sums[0], np.nan)) ** 0.5


def thin(x: Tensor, size: int = 1080) -> Tensor:
    r"""Keep about a given number of longitudes of fields, by the same step along the latitude, for light files.

    Arguments:
        x    : Fields (..., Y, X).
        size : Number of longitudes kept, about.

    Returns:
        x : Thinned fields (..., Y', X').
    """

    step = math.ceil(x.shape[-1] / size)

    return x[..., ::step, ::step]


def merge(paths: Sequence[Path]) -> dict[str, np.ndarray]:
    r"""Merge the files of the parallel tasks of a diagnostic, their arrays stacked along a first axis of days.

    Arguments:
        paths : Files of the tasks (.npz), each array having the days of its task as first axis.

    Returns:
        arrays : Arrays of every task, concatenated.
    """

    # Security
    assert len(paths) > 0, "ERROR - No file to merge, run the tasks of the diagnostic first."

    parts = [np.load(path, allow_pickle=False) for path in sorted(paths)]

    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0].files}


def plot_profiles(
    profiles: dict[str, np.ndarray],
    depths: np.ndarray,
    variables: Sequence[str],
    label: str,
) -> plt.Figure:
    r"""Plot the profile of a score along the depth for each variable: its median over the days, and their spread.

    Arguments:
        profiles  : Score of each model, by name, per day, variable and level (D, C, Z).
        depths    : Depth of each level (Z,) [m].
        variables : Name of each variable (C,).
        label     : Label of the score, e.g. 'RMSE'.

    Returns:
        fig : Figure, one panel per variable, with the bands of the quantiles 25-75 % and 5-95 % of the days.
    """

    fig, axes = plt.subplots(
        1, len(variables), figsize=(3.2 * len(variables), 4.2), sharey=True, layout="constrained"
    )
    axes = np.atleast_1d(axes)
    for c, (ax, variable) in enumerate(zip(axes, variables, strict=True)):
        for name, values in profiles.items():
            q = np.nanquantile(values[:, c], [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
            (line,) = ax.plot(q[2], depths, label=name[0].upper() + name[1:])
            ax.fill_betweenx(depths, q[1], q[3], color=line.get_color(), alpha=0.25, linewidth=0)
            ax.fill_betweenx(depths, q[0], q[4], color=line.get_color(), alpha=0.1, linewidth=0)
        ax.set_title(variable)
        ax.set_xlabel(label)
        ax.set_yscale("symlog", linthresh=10.0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Depth [m]")
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False)

    return fig


def plot_regions() -> plt.Figure:
    r"""Plot the map of the regions of the scores.

    Returns:
        fig : Figure of the boxes of REGIONS, the whole ocean left out.
    """

    import cartopy.crs as ccrs

    fig = plt.figure(figsize=(9.0, 4.5), layout="constrained")
    ax = fig.add_subplot(projection=ccrs.PlateCarree(central_longitude=-150.0))
    ax.set_global()
    ax.coastlines(linewidth=0.5)
    for i, (name, (south, north, west, east)) in enumerate(list(REGIONS.items())[1:]):
        width = (east - west) % 360.0 or 360.0
        ax.add_patch(
            plt.Rectangle(
                (west, south),
                width,
                north - south,
                fill=False,
                edgecolor=plt.get_cmap("tab20")(i),
                linewidth=1.5,
                transform=ccrs.PlateCarree(),
                label=name[0].upper() + name[1:],
            )
        )
    fig.legend(loc="outside lower center", ncols=4, frameon=False)

    return fig


def fix_colors(
    fig: plt.Figure, limits: list[tuple[float, float]] | None = None
) -> list[tuple[float, float]]:
    r"""Give the panels of a figure of plot_fields the colour limits of another one, e.g. the first frame of an animation.

    Arguments:
        fig    : Figure of albus.figures.plot_fields.
        limits : Colour limits of each panel, None to only read those of the figure.

    Returns:
        limits : Colour limits of each panel of the figure.
    """

    panels = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    meshes = [next(c for c in ax.collections if isinstance(c, QuadMesh)) for ax in panels]
    if limits is not None:
        for mesh, (low, high) in zip(meshes, limits, strict=True):
            mesh.set_clim(low, high)

    return [mesh.get_clim() for mesh in meshes]


def pad_frames(frames: list[np.ndarray]) -> list[np.ndarray]:
    r"""Pad the frames of an animation in white to the size of the largest one.

    Arguments:
        frames : Images (H, W, 3) in uint8, whose sizes follow the labels of their colour bars.

    Returns:
        frames : Images of the same size.
    """

    shape = np.max([frame.shape for frame in frames], axis=0)

    return [
        np.pad(
            frame,
            [(0, s - n) for s, n in zip(shape, frame.shape, strict=True)],
            constant_values=255,
        )
        for frame in frames
    ]
