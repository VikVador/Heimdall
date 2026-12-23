r"""Diagnose a trained autoencoder on days it was not trained on: scores per region, variable and level, maps, spectra and figures."""

import argparse
import cartopy.crs as ccrs
import csv
import matplotlib.pyplot as plt
import numpy as np
import torch

from albus.figures import gif, plot_curves, plot_fields, render, save
from albus.metrics import power_spectrum
from omegaconf import OmegaConf
from shaggy.dataloader import get_fixed_indices
from shaggy.tools import load_config, load_weights

from heimdall.config import PATH_DATASETS, PATH_MODELS
from heimdall.data import (
    DATASET_DATES_TEST,
    DATASET_DATES_VALIDATION,
    DATASET_REGION,
    DATASET_VARIABLES,
    FAKE_OBSERVATIONS,
)
from heimdall.data.dataset import HeimdallDataset, get_excluded_days
from heimdall.data.tools import coarsen, crop, decode, open_zarr
from heimdall.diagnostics import (
    NAMES,
    REGIONS,
    coordinates,
    fix_colors,
    merge,
    pad_frames,
    plot_profiles,
    plot_regions,
    region_weights,
    rmse,
    scores,
    thin,
)
from heimdall.model.autoencoders import AutoEncoder

# fmt: off
#
# ----- Splits, depths of the maps [m], layers of the table [m], box of the spectra (open ocean), longitude of the
# section [°] and depth of the animations [m]
#
SPLITS      = {"validation": DATASET_DATES_VALIDATION, "test": DATASET_DATES_TEST}
DEPTHS_MAPS = [0.0, 100.0, 500.0, 2000.0]
LAYERS      = {"surface": (0.0, 1.0), "0-100 m": (0.0, 100.0), "0-1000 m": (0.0, 1000.0), "1000-2000 m": (1000.0, 2000.0), "below 2000 m": (2000.0, 1e5), "every level": (0.0, 1e5)}
BOX         = (-40.0, 0.0, -150.0, -100.0)
SECTION     = -30.0
DEPTH       = 200.0


def load(run: str, checkpoint: str, split: str, device: torch.device) -> tuple[AutoEncoder, HeimdallDataset, np.ndarray]:
    r"""Load a trained autoencoder, the test days of its modality and the depths of its levels.

    Arguments:
        run        : Folder of the trained autoencoder in PATH_MODELS.
        checkpoint : Checkpoint of the run.
        split      : Split of the days, 'test' or 'validation'.
        device     : Target device.

    Returns:
        model   : Autoencoder in evaluation mode.
        dataset : Days of the split of its modality.
        depths  : Depth of each level [m], 0 for surface fields.
    """

    path    = PATH_MODELS / run / checkpoint
    model   = load_weights(AutoEncoder(**OmegaConf.to_container(load_config(path))), path, device=str(device)).eval()
    dataset = HeimdallDataset(*SPLITS[split], model.modality, coarsening=model.encoder.coarsening, excluded_days=get_excluded_days(model.modality))
    depths  = np.zeros(1)
    if "z" in DATASET_REGION[model.modality]:
        depths = open_zarr(PATH_DATASETS[model.modality]).depth.values[DATASET_REGION[model.modality]["z"]]

    return model, dataset, depths


@torch.no_grad()
def reconstruct(model: AutoEncoder, x: torch.Tensor) -> torch.Tensor:
    r"""Encode and decode the fields of a day, in bfloat16 as in the training.

    Arguments:
        model : Autoencoder.
        x     : Standardized fields (C, [Z,] Y, X).

    Returns:
        x_hat : Reconstructed fields (C, [Z,] Y, X), in float32.
    """

    with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16):
        return model(x[None])[0][0].float()


def clean_surface(dataset: HeimdallDataset, date: str) -> torch.Tensor:
    r"""Read the surface of GLORYS a fake observation was made from, standardized as the observation.

    Arguments:
        dataset : Dataset of a fake observation.
        date    : Date string 'YYYY-MM-DD'.

    Returns:
        x : True surface field (1, Y, X), NaN on land.
    """

    variable = FAKE_OBSERVATIONS[dataset.modality][1]
    glorys   = crop(open_zarr(PATH_DATASETS["glorys"]).isel(depth=0), DATASET_REGION[dataset.modality], 0)
    x        = torch.from_numpy(decode(glorys[variable].sel(time=date)))[None]
    mask     = x.isfinite() & (dataset.mask > 0)
    if dataset.coarsening > 1:
        x, mask = coarsen(x, mask, dataset.coarsening)

    return torch.where(mask, (x - dataset.mean) / dataset.std, torch.nan)


def thin_coordinates(modality: str, coarsening: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute the latitudes and longitudes of the thinned maps of a modality.

    Arguments:
        modality   : Name of the modality, a key of DATASET_VARIABLES.
        coarsening : Number of points averaged along the latitude and along the longitude.

    Returns:
        lat : Latitudes of the thinned maps (Y',) [°].
        lon : Longitudes of the thinned maps (X',) [°].
    """

    lat, lon = coordinates(modality, coarsening)
    step     = len(lon) // thin(lon[None]).shape[-1]

    return lat[::step].numpy(), lon[::step].numpy()


def diagnose(run: str, checkpoint: str, split: str, days: int, task: int, tasks: int) -> None:
    r"""Compute the scores of the days of a task, saved in one small file per task.

    Arguments:
        run        : Folder of the trained autoencoder in PATH_MODELS.
        checkpoint : Checkpoint of the run.
        split      : Split of the days, 'test' or 'validation'.
        days       : Number of days, evenly spread and the same for every autoencoder of a modality.
        task       : Index of the task among the parallel ones.
        tasks      : Number of parallel tasks.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, dataset, depths = load(run, checkpoint, split, device)
    lat, lon = coordinates(model.modality, model.encoder.coarsening)
    weights  = region_weights(lat, lon).to(device)
    levels   = [int(np.abs(depths - d).argmin()) for d in DEPTHS_MAPS[: len(depths)]]
    rows     = (lat >= BOX[0]) & (lat <= BOX[1])
    columns  = (lon >= BOX[2]) & (lon <= BOX[3])
    section  = int((lon - SECTION).abs().argmin())
    fake     = model.modality in FAKE_OBSERVATIONS

    # Surface fields get an axis of one level, every array then being (C, Z, Y, X)
    lift      = lambda v: v if len(depths) > 1 else v[:, None]
    mean, std = lift(dataset.mean.to(device)), lift(dataset.std.to(device))

    arrays = {"dates": [], "scores": [], "spectra": [], "scores_clean": [], "scores_noise": []}
    maps   = 0.0
    for n, i in enumerate(get_fixed_indices(len(dataset), min(days, len(dataset)))[task::tasks]):
        x, mask = (lift(v.to(device)) for v in dataset.preprocess(dataset.dates[i]))
        x_hat   = lift(reconstruct(model, x if len(depths) > 1 else x[:, 0]))
        error   = torch.where(mask, (x_hat - x) * std, 0.0)

        arrays["dates"].append(dataset.dates[i])
        arrays["scores"].append(scores(error, mask, weights).cpu().numpy())

        # A fake observation is also compared to the truth it hides: what the autoencoder removes from its error
        if fake:
            clean = lift(clean_surface(dataset, dataset.dates[i]).to(device))
            ocean = clean.isfinite()
            arrays["scores_clean"].append(scores((x_hat - clean.nan_to_num()) * std, ocean, weights).cpu().numpy())
            arrays["scores_noise"].append(scores((x - clean.nan_to_num()) * std, mask, weights).cpu().numpy())

        # Sums of the maps of the error at a few depths: count, error and squared error
        maps = maps + thin(torch.stack([mask.float(), error, error.square()])[:, :, levels]).cpu().numpy()

        # Spectra of the surface of the truth, of the reconstruction and of the error, in a box of open ocean
        surface = torch.stack([x[:, 0], x_hat[:, 0], x_hat[:, 0] - x[:, 0]])[..., rows, :][..., columns]
        arrays["spectra"].append(power_spectrum(surface, "N C Y X", "Y X").cpu().numpy())

        # The first day of the task is kept as an example: its surface and a section along the latitudes
        if n == 0:
            pair    = torch.stack([torch.where(mask, v * std + mean, torch.nan) for v in (x, x_hat)])
            example = {"example": thin(pair[:, :, 0])[None].cpu().numpy()}
            if len(depths) > 1:
                example["section"] = pair[..., section][None].cpu().numpy()

    path = PATH_MODELS / run / "diagnostics" / checkpoint / "parts"
    path.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.stack(values) for key, values in arrays.items() if len(values) > 0}
    np.savez(path / f"{task:04d}.npz", maps=maps[None], **arrays, **example)


def aggregate(run: str, checkpoint: str) -> None:
    r"""Merge the files of the tasks into a table of scores and the figures of the diagnostic.

    Arguments:
        run        : Folder of the trained autoencoder in PATH_MODELS.
        checkpoint : Checkpoint of the run.
    """

    path     = PATH_MODELS / run / "diagnostics" / checkpoint
    arrays   = merge(list((path / "parts").glob("*.npz")))
    config   = OmegaConf.to_container(load_config(PATH_MODELS / run / checkpoint))["encoder"]
    modality = config["modality"]
    names    = [NAMES[v] for v in DATASET_VARIABLES[modality]]
    lat, lon = thin_coordinates(modality, config.get("coarsening", 1))
    depths   = np.zeros(1)
    if "z" in DATASET_REGION[modality]:
        depths = open_zarr(PATH_DATASETS[modality]).depth.values[DATASET_REGION[modality]["z"]]

    # Table of the scores, in the units of the variables: the floor of anything decoded by this autoencoder
    references = {"input": "scores", "truth": "scores_clean", "noise of the input": "scores_noise"}
    with open(path / "scores.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["reference", "region", "variable", "layer", "rmse", "bias"])
        for reference, key in references.items():
            if key not in arrays:
                continue
            for r, region in enumerate(REGIONS):
                for c, name in enumerate(names):
                    for layer, (top, bottom) in list(LAYERS.items())[: len(LAYERS) if len(depths) > 1 else 1]:
                        inside = (depths >= top) & (depths <= bottom)
                        if not inside.any():
                            continue
                        count, total, squares = arrays[key][:, :, r, c][:, :, inside].sum(axis=(0, 2))
                        if count > 0:
                            writer.writerow([reference, region, name, layer, f"{(squares / count) ** 0.5:.5f}", f"{total / count:.5f}"])

    # Map of the regions, and profiles of the error of each day along the depth, per region
    save(plot_regions(), path / "figures" / "regions.pdf")
    if len(depths) > 1:
        for r, region in enumerate(REGIONS):
            fig = plot_profiles({"reconstruction": rmse(arrays["scores"].swapaxes(0, 1)[:, :, r])}, depths, names, "RMSE")
            save(fig, path / "figures" / f"profiles-{region.replace(' ', '-')}.pdf")

    # Maps of the error and of the bias at a few depths
    count, total, squares = arrays["maps"].sum(axis=0)
    count = np.where(count > 0, count, np.nan)
    for k, depth in enumerate(DEPTHS_MAPS[: len(depths)]):
        for label, field, signed in (("rmse", (squares / count) ** 0.5, False), ("bias", total / count, True)):
            fig = plot_fields({name: field[c, k] for c, name in enumerate(names)}, lon, lat, projection=ccrs.PlateCarree(), signed=signed, metric=None if signed else "skill", ncols=2)
            save(fig, path / "figures" / f"map-{label}-{int(depth):04d}m.pdf")

    # Spectra of the surface: where the reconstruction loses the small scales
    truth, reconstruction, error = arrays["spectra"].mean(axis=0)
    for c, name in enumerate(names):
        fig, ax = plt.subplots(figsize=(4.5, 3.5), layout="constrained")
        plot_curves(ax, {"truth": truth[c, 1:], "reconstruction": reconstruction[c, 1:], "error": error[c, 1:]}, log=True)
        ax.set_xlabel("Wavenumber")
        ax.set_ylabel("Power")
        ax.legend(frameon=False)
        save(fig, path / "figures" / f"spectrum-{name}.pdf")

    # Example of a day: the surface, and a section along the latitudes
    truth, reconstruction = arrays["example"][0]
    fields = {name: np.stack([truth[c], reconstruction[c]]) for c, name in enumerate(names)}
    save(plot_fields(fields, lon, lat, rows=["Truth", "Reconstruction"], projection=ccrs.PlateCarree()), path / "figures" / "example-surface.pdf")
    fields = {name: reconstruction[c] - truth[c] for c, name in enumerate(names)}
    save(plot_fields(fields, lon, lat, projection=ccrs.PlateCarree(), signed=True, ncols=2), path / "figures" / "example-surface-error.pdf")
    if "section" in arrays:
        truth, reconstruction = arrays["section"][0]
        latitudes = coordinates(modality, config.get("coarsening", 1))[0].numpy()
        fields    = {name: np.stack([truth[c], reconstruction[c]]) for c, name in enumerate(names)}
        save(plot_fields(fields, latitudes, depths, rows=["Truth", "Reconstruction"], vertical=True, xlabel="Latitude [°]"), path / "figures" / "example-section.pdf")


def animate(run: str, checkpoint: str, split: str, days: int) -> None:
    r"""Animate consecutive days, the truth, the reconstruction and their difference: at the surface, and for a volume
    at a depth, along a meridian and along the equator.

    Arguments:
        run        : Folder of the trained autoencoder in PATH_MODELS.
        checkpoint : Checkpoint of the run.
        split      : Split of the days, 'validation' or 'test'.
        days       : Number of consecutive days.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, dataset, depths = load(run, checkpoint, split, device)
    lat, lon  = (v.numpy() for v in coordinates(model.modality, model.encoder.coarsening))
    names     = [NAMES[v] for v in DATASET_VARIABLES[model.modality]]
    lift      = lambda v: v if len(depths) > 1 else v[:, None]
    mean, std = lift(dataset.mean.to(device)), lift(dataset.std.to(device))
    step      = len(lon) // thin(torch.zeros(1, len(lon))).shape[-1]
    maps      = {"projection": ccrs.PlateCarree()}

    # Each plane cuts the fields (C, Z, Y, X) and has its coordinates, a section being drawn against the depth
    level  = int(np.abs(depths - DEPTH).argmin())
    planes = {"surface": (lambda v: v[:, 0, ::step, ::step], lon[::step], lat[::step], maps)}
    if len(depths) > 1:
        planes |= {
            f"depth-{int(depths[level]):04d}m" : (lambda v: v[:, level, ::step, ::step], lon[::step], lat[::step], maps),
            "meridian"                          : (lambda v: v[..., int(np.abs(lon - SECTION).argmin())], lat, depths, {"vertical": True, "xlabel": "Latitude [°]"}),
            "equator"                           : (lambda v: v[:, :, int(np.abs(lat).argmin())], lon, depths, {"vertical": True, "xlabel": "Longitude [°]"}),
        }

    # Each figure takes the colours of the first day of its animation, is turned into an image at once, then closed
    frames = {f"{plane}-{kind}": [] for plane in planes for kind in ("values", "errors")}
    limits = {}

    def image(key: str, fig: plt.Figure) -> None:
        r"""Add a figure to the frames of an animation, with the colour limits of its first frame."""

        limits[key] = fix_colors(fig, limits.get(key))
        frames[key].append(render(fig))
        plt.close(fig)

    for date in dataset.dates[:days]:
        x, mask = (lift(v.to(device)) for v in dataset.preprocess(date))
        x_hat   = lift(reconstruct(model, x if len(depths) > 1 else x[:, 0]))
        truth, reconstruction = (torch.where(mask, v * std + mean, torch.nan) for v in (x, x_hat))
        for plane, (cut, x_axis, y_axis, kwargs) in planes.items():
            a, b   = cut(truth).cpu().numpy(), cut(reconstruction).cpu().numpy()
            fields = {name: np.stack([a[c], b[c]]) for c, name in enumerate(names)}
            image(f"{plane}-values", plot_fields(fields, x_axis, y_axis, rows=["Truth", "Reconstruction"], **kwargs))
            fields = {name: b[c] - a[c] for c, name in enumerate(names)}
            image(f"{plane}-errors", plot_fields(fields, x_axis, y_axis, signed=True, ncols=2, **kwargs))

    path = PATH_MODELS / run / "diagnostics" / checkpoint / "figures"
    path.mkdir(parents=True, exist_ok=True)
    for key, images in frames.items():
        gif(pad_frames(images), path / f"animation-{key}.gif")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Diagnose a trained autoencoder on days it was not trained on.")
    parser.add_argument("--run",        type=str, required=True,             help="Folder of the trained autoencoder in PATH_MODELS.")
    parser.add_argument("--checkpoint", type=str, default="best-validation", help="Checkpoint of the run.")
    parser.add_argument("--split",      type=str, default="validation",      help="Split of the days, validation or test.")
    parser.add_argument("--days",       type=int, default=128,               help="Number of days of the scores, evenly spread.")
    parser.add_argument("--task",       type=int, default=0,                 help="Index of the task among the parallel ones.")
    parser.add_argument("--tasks",      type=int, default=1,                 help="Number of parallel tasks, each with its own days.")
    parser.add_argument("--aggregate",  action="store_true",                 help="Merge the files of the tasks into the table and the figures (CPU).")
    parser.add_argument("--animate",    type=int, default=0,                 help="Number of consecutive days to animate instead of the scores.")

    # Launched by cluster/jobs/task.sbatch: a job array on GPUs for the scores, then a CPU job to aggregate
    args = parser.parse_args()
    if args.aggregate:
        aggregate(args.run, args.checkpoint)
    elif args.animate > 0:
        animate(args.run, args.checkpoint, args.split, args.animate)
    else:
        diagnose(args.run, args.checkpoint, args.split, args.days, args.task, args.tasks)
