r"""Generate the fake observations: the surface of GLORYS at full resolution, with the error of a satellite product."""

import argparse
import cartopy.crs as ccrs
import dask.array
import numpy as np
import shutil
import xarray as xr
import zarr

from albus.figures import plot_fields, save
from pathlib import Path

from heimdall.config import FAKE_VARIABLES, PATH_ANALYSIS, PATH_DATASETS
from heimdall.data import FAKE_MASKS, FAKE_NOISE, VARIABLES_BOUNDS
from heimdall.data.observations import add_noise, nearest_points, observed_points, pack
from heimdall.data.tools import decode, open_zarr
from heimdall.diagnostics import NAMES

# fmt: off
#
# ----- Identifier of each style in the seeds of the errors
#
STYLES = {"l4": 0, "l3": 1}


def create_store(path: Path, glorys: xr.Dataset) -> None:
    r"""Create the store of a style, no day being generated yet, on the grid and with the packing of GLORYS.

    Arguments:
        path   : Path of the store.
        glorys : Store of GLORYS, opened with open_zarr.
    """

    if path.exists():
        return

    shape  = (glorys.sizes["time"], glorys.sizes["latitude"], glorys.sizes["longitude"])
    chunks = (1, *shape[1:])
    empty  = dask.array.full(shape, np.nan, dtype=np.float32, chunks=chunks)
    keys   = ("scale_factor", "add_offset", "_FillValue")

    variables = {v: (["time", "latitude", "longitude"], empty, {k: a for k, a in glorys[v].attrs.items() if k not in keys}) for v in FAKE_VARIABLES}
    encoding  = {v: {"dtype": "int16", "chunks": chunks, **{k: glorys[v].attrs[k] for k in keys}} for v in FAKE_VARIABLES}
    variables["generated"] = ("time", np.zeros(shape[0], dtype=bool))

    # One chunk per day for the flags too, the tasks writing their days at the same time
    encoding["generated"] = {"chunks": (1,)}

    # Written aside then renamed, several jobs starting at the same time
    temporary = path.with_name(f"{path.name}.{np.random.randint(1 << 30)}")
    xr.Dataset(variables, coords={c: glorys[c] for c in ("time", "latitude", "longitude")}).to_zarr(temporary, mode="w", compute=False, encoding=encoding)
    try:
        temporary.rename(path)
    except OSError:
        shutil.rmtree(temporary)


def generate(style: str, task: int, tasks: int, period: tuple[str, str]) -> None:
    r"""Generate the days of a style not generated yet, among those of a task.

    Arguments:
        style  : Style of the fake observations, 'l4' (complete) or 'l3' (gaps of the real L3 products).
        task   : Index of the task, the days being split evenly between the tasks.
        tasks  : Number of tasks.
        period : First and last dates 'YYYY-MM-DD' of the days to generate.
    """

    # Security
    assert style in STYLES, f"ERROR - style must be one of {list(STYLES)}, got {style}."
    assert 0 <= task < tasks, f"ERROR - task must be in [0, {tasks}), got {task}."

    path   = Path(PATH_DATASETS[f"fake_{style}_thetao"])
    glorys = open_zarr(PATH_DATASETS["glorys"])
    create_store(path, glorys)
    store  = zarr.open_group(path, mode="r+")
    dates  = glorys.time.dt.strftime("%Y-%m-%d").values

    # The real products giving their gaps to each variable, and where each point of GLORYS lies in them
    if style == "l3":
        products = {m: open_zarr(PATH_DATASETS[m]) for ms in FAKE_MASKS.values() for m in ms}
        points   = {m: nearest_points(p, glorys) for m, p in products.items()}

    surface = glorys.isel(depth=0)
    days    = np.flatnonzero((dates >= period[0]) & (dates <= period[1]))
    for i in np.array_split(days, tasks)[task]:
        if store["generated"][i]:
            continue

        day, masks = surface.sel(time=dates[i]), {}
        for c, variable in enumerate(FAKE_VARIABLES):
            x         = decode(day[variable])
            low, high = VARIABLES_BOUNDS[variable]
            x         = np.where((x >= low) & (x <= high), x, np.nan)
            seed      = [int(dates[i].replace("-", "")), c, STYLES[style]]
            x         = add_noise(x, *FAKE_NOISE[style][variable], seed)

            # Variables sharing their products share their gaps (the two currents)
            if style == "l3":
                key = tuple(FAKE_MASKS[variable])
                if key not in masks:
                    masks[key], _ = observed_points([products[m] for m in key], [points[m] for m in key], dates[i], seed)
                x = np.where(masks[key], x, np.nan)

            attrs              = glorys[variable].attrs
            store[variable][i] = pack(x, attrs["scale_factor"], attrs["add_offset"], attrs["_FillValue"])
        store["generated"][i] = True
        print(dates[i], flush=True)


def figure(date: str) -> None:
    r"""Plot the surface of GLORYS on a day next to its fake observations, complete and with gaps, on the same colors.

    Arguments:
        date : Date string 'YYYY-MM-DD', generated in both styles.
    """

    glorys   = open_zarr(PATH_DATASETS["glorys"]).isel(depth=0).sel(time=date)
    fakes    = [open_zarr(PATH_DATASETS[f"fake_{style}_thetao"]).sel(time=date) for style in STYLES]
    lat, lon = glorys.latitude.values[::4], glorys.longitude.values[::4]
    fields   = {NAMES[v]: np.stack([decode(store[v])[::4, ::4] for store in (glorys, *fakes)]) for v in FAKE_VARIABLES}

    fig = plot_fields(fields, lon, lat, rows=["GLORYS", "Fake L4", "Fake L3"], projection=ccrs.PlateCarree())
    save(fig, PATH_ANALYSIS / "fake-observations" / f"{date}.pdf")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Generate the fake observations of a style.")
    parser.add_argument("--style", type=str, default="l4", help="Style of the fake observations, l4 or l3.")
    parser.add_argument("--task", type=int, default=0, help="Index of the task, e.g. of a job array.")
    parser.add_argument("--tasks", type=int, default=1, help="Number of tasks sharing the days.")

    parser.add_argument("--period", type=str, nargs=2, default=("2000-01-01", "2025-12-31"), help="First and last dates to generate.")
    parser.add_argument("--figure", type=str, default=None, help="Date of a figure of both styles next to GLORYS, instead of generating.")

    # Launched by cluster/jobs/task.sbatch on CPUs, as a job array
    args = parser.parse_args()
    if args.figure is not None:
        figure(args.figure)
    else:
        generate(args.style, args.task, args.tasks, tuple(args.period))
