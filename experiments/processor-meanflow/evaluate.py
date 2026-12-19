r"""Evaluate a trained processor on windows it was not trained on: latent and decoded scores against linear interpolation and the floor of the autoencoder."""

import argparse
import cartopy.crs as ccrs
import csv
import importlib.util
import matplotlib.pyplot as plt
import numpy as np
import torch

from albus.figures import plot_curves, plot_fields, save
from albus.metrics import continuous_ranked_probability_score
from omegaconf import OmegaConf
from pathlib import Path
from shaggy.dataloader import get_fixed_indices
from shaggy.tools import load_config, load_weights

from heimdall.config import PATH_DATASETS, PATH_MODELS
from heimdall.data import DATASET_REGION, DATASET_VARIABLES
from heimdall.data.dataset import HeimdallDataset
from heimdall.data.latents import LatentDataset
from heimdall.data.tools import open_zarr
from heimdall.diagnostics import (
    NAMES,
    REGIONS,
    coordinates,
    merge,
    plot_profiles,
    region_weights,
    rmse,
    scores,
    thin,
)
from heimdall.model.meanflow import sample

# The functions of the training script (its folder is not a package): model, decoder and members
SPEC = importlib.util.spec_from_file_location("train", Path(__file__).parent / "train.py")
train = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train)

# fmt: off
#
# ----- Cases of the evaluation and models compared in the decoded space
#
CASES  = ["observations", "no observation"]
MODELS = [*CASES, "linear interpolation", "autoencoder"]


def evaluate(run: str, checkpoint: str, split: str, windows: int, members: int, steps: list[int], task: int, tasks: int) -> None:
    r"""Compute the scores of the test windows of a task, saved in one small file per task.

    Arguments:
        run        : Folder of the trained processor in PATH_MODELS.
        checkpoint : Checkpoint of the run.
        split      : Split of the windows, 'test' or 'validation'.
        windows    : Number of windows, evenly spread and the same for every processor.
        members    : Number of members drawn for each window.
        steps      : Numbers of evaluations of the processor to compare, the first one being decoded.
        task       : Index of the task among the parallel ones.
        tasks      : Number of parallel tasks.
    """

    # Security
    assert members >= 2, f"ERROR - The spread and the fair CRPS need at least 2 members, got {members}."

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config  = OmegaConf.to_container(load_config(PATH_MODELS / run / checkpoint))
    blanket = config["blanket"]
    dataset = LatentDataset(config["latents"], split, config["block"], blanket, coverage=True)
    model   = load_weights(train.build_model(config, config["shapes"], device), PATH_MODELS / run / checkpoint, device=str(device)).eval()
    autoencoder, statistics = train.load_decoder(config["latents"]["glorys"], dataset, device)

    # True fields on the grid of the autoencoder, and the weights of the regions on it
    fields  = HeimdallDataset(dataset.dates[0], dataset.dates[-1], "glorys", coarsening=autoencoder.encoder.coarsening)
    weights = region_weights(*coordinates("glorys", autoencoder.encoder.coarsening)).to(device)
    std     = fields.std.to(device)
    center  = config["block"] // 2

    arrays = {"dates": [], "latent": [], "decoded": [], "decoded_crps": [], "decoded_sampling": []}
    maps   = 0.0
    for n, i in enumerate(get_fixed_indices(len(dataset), min(windows, len(dataset)))[task::tasks]):
        x, y, _, dates = dataset[i]
        batch = (x[None], {k: v[None] for k, v in y.items()}, None, [[d] for d in dates])
        x_left, x, x_right, y, cond = train.prepare(batch, blanket, device)

        # Members of each case and number of steps, drawn from the same noise
        draws = {}
        for case in CASES:
            network = train.velocity(model, x_left, x_right, y if case == "observations" else {}, cond)
            for count in steps:
                noise = torch.Generator(device).manual_seed(i)
                draws[case, count] = torch.cat([sample(network, torch.randn(x.shape, device=device, generator=noise), count) for _ in range(members)])

        # Latent scores of each day of the block: CRPS, error of the mean of the members and their spread
        guess  = model.first_guess(x_left, x_right)
        latent = [[
            torch.stack([
                continuous_ranked_probability_score(x[0], draws[case, count], "E B C Z Y X", "E", "C Z Y X"),
                (draws[case, count].mean(dim=0) - x[0]).square().mean(dim=(1, 2, 3, 4)).sqrt(),
                draws[case, count].var(dim=0).mean(dim=(1, 2, 3, 4)).sqrt() if members > 1 else torch.zeros(len(x[0]), device=device),
            ])
            for count in steps] for case in CASES
        ]
        error = (guess[0] - x[0]).abs().mean(dim=(1, 2, 3, 4)), (guess[0] - x[0]).square().mean(dim=(1, 2, 3, 4)).sqrt()
        arrays["latent"].append(torch.stack([torch.stack(case) for case in latent]).cpu().numpy())
        arrays.setdefault("latent_interpolation", []).append(torch.stack(error).cpu().numpy())

        # Decoded scores of each day of the block, against the true fields: the mean of the members of each case,
        # linear interpolation and the decoded true latents (the floor of the autoencoder)
        decoded, crps = [], []
        for day in range(config["block"]):
            truth, mask = (v.to(device) for v in fields.preprocess(dates[blanket + day]))
            states      = [draws[case, steps[0]][:, day] for case in CASES] + [guess[0, day][None], x[0, day][None]]
            states      = [train.decode(autoencoder, statistics, z) for z in states]
            means       = [state.mean(dim=0) for state in states]
            decoded.append(torch.stack([scores((mean - truth) * std, mask, weights) for mean in means]))

            # The CRPS of the members of each case, a point at a time, then summed as the errors (weight and sum only)
            fair = [continuous_ranked_probability_score(truth, state, "E C Z Y X", "E", "") * std for state in states[:2]]
            crps.append(torch.stack([scores(value, mask, weights)[:2] for value in fair]))

            # Maps of the surface error of the central day, and the fields of the first window as an example
            if day == center:
                surface = torch.stack([torch.where(mask, (mean - truth) * std, 0.0)[:, 0] for mean in means])
                maps    = maps + thin(torch.stack([mask[:, 0].float().expand_as(surface), surface.square()])).cpu().numpy()
                if n == 0:
                    example = torch.stack([torch.where(mask, v * std + fields.mean.to(device), torch.nan)[:, 0] for v in (truth, *means)])
                    example = thin(example)[None].cpu().numpy()
        # Decoded central day of each case and number of steps: sums of the squared error of the mean of the members,
        # of their variance and of their CRPS, to see how the number of steps changes the calibration
        truth, mask = (v.to(device) for v in fields.preprocess(dates[blanket + center]))
        sampling    = []
        for case in CASES:
            for count in steps:
                state = train.decode(autoencoder, statistics, draws[case, count][:, center])
                fair  = continuous_ranked_probability_score(truth, state, "E C Z Y X", "E", "") * std
                sampling.append(torch.stack([scores((state.mean(dim=0) - truth) * std, mask, weights)[[0, 2]], scores(state.std(dim=0) * std, mask, weights)[[0, 2]], scores(fair, mask, weights)[:2]]))
                del state, fair
        arrays["decoded_sampling"].append(torch.stack(sampling).unflatten(0, (len(CASES), len(steps))).cpu().numpy())
        arrays["decoded"].append(torch.stack(decoded).cpu().numpy())
        arrays["decoded_crps"].append(torch.stack(crps).cpu().numpy())
        arrays["dates"].append(dates[blanket])
        print(dates[blanket], flush=True)

    path = PATH_MODELS / run / "diagnostics" / checkpoint / "parts"
    path.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.stack(values) for key, values in arrays.items()}
    np.savez(path / f"{task:04d}.npz", maps=maps[None], example=example, steps=np.array(steps)[None], members=np.array([members]), coarsening=np.array([autoencoder.encoder.coarsening]), **arrays)


def aggregate(run: str, checkpoint: str) -> None:
    r"""Merge the files of the tasks into the tables of scores, the figures and the answer of the study.

    Arguments:
        run        : Folder of the trained processor in PATH_MODELS.
        checkpoint : Checkpoint of the run.
    """

    path    = PATH_MODELS / run / "diagnostics" / checkpoint
    arrays  = merge(list((path / "parts").glob("*.npz")))
    names   = [NAMES[v] for v in DATASET_VARIABLES["glorys"]]
    depths  = open_zarr(PATH_DATASETS["glorys"]).depth.values[DATASET_REGION["glorys"]["z"]]
    steps   = arrays["steps"][0].tolist()
    decoded = arrays["decoded"]
    block   = decoded.shape[1]
    center  = block // 2

    # Scores of each case and number of steps: CRPS, skill (error of the mean of the members), spread and their ratio,
    # corrected for the number of members (1 for a calibrated ensemble). In the latent space over the windows and the
    # days of the block, then for the decoded central day of the whole ocean
    members  = int(arrays["members"][0])
    ratio    = lambda spread, skill: ((members + 1) / members) ** 0.5 * spread / skill
    sampling = arrays["decoded_sampling"].sum(axis=0)
    with open(path / "sampling.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["space", "variable", "layer", "case", "steps", "crps", "skill", "spread", "spread / skill"])
        for c, case in enumerate(CASES):
            for k, count in enumerate(steps):
                crps, skill, spread = arrays["latent"][:, c, k].mean(axis=(0, 2))
                writer.writerow(["latent", "every channel", "every level", case, count, f"{crps:.5f}", f"{skill:.5f}", f"{spread:.5f}", f"{ratio(spread, skill):.3f}"])
        crps, skill = arrays["latent_interpolation"].mean(axis=(0, 2))
        writer.writerow(["latent", "every channel", "every level", "linear interpolation", 0, f"{crps:.5f}", f"{skill:.5f}", "0", "0"])
        for c, case in enumerate(CASES):
            for k, count in enumerate(steps):
                for v, name in enumerate(names):
                    for layer, levels in (("surface", slice(0, 1)), ("every level", slice(None))):
                        skill, spread, crps = (float(q[1] / q[0]) for q in sampling[c, k, :, :, 0, v, levels].sum(axis=-1))
                        writer.writerow(["decoded", name, layer, case, count, f"{crps:.5f}", f"{skill ** 0.5:.5f}", f"{spread ** 0.5:.5f}", f"{ratio(spread ** 0.5, skill ** 0.5):.3f}"])

    # The same latent scores against the number of steps
    crps, skill, spread = arrays["latent"].mean(axis=(0, 4)).transpose(2, 0, 1)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for ax, values, label in zip(axes, (crps, skill, ratio(spread, skill)), ("CRPS", "Skill (RMSE of the mean)", "Spread / skill"), strict=True):
        plot_curves(ax, {case: values[c] for c, case in enumerate(CASES)})
        ax.set_xticks(range(1, len(steps) + 1), steps)
        ax.set_xlabel("Sampling steps")
        ax.set_ylabel(f"{label}, latent space")
    axes[0].legend(frameon=False)
    save(fig, path / "figures" / "sampling-latent.pdf")

    # Decoded error of each model, per region, variable and day of the block, over every level
    total, total_crps = decoded.sum(axis=0), arrays["decoded_crps"].sum(axis=0)
    with open(path / "scores.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "region", "variable", "day", "rmse", "rmse surface", "crps", "crps surface"])
        for m, model in enumerate(MODELS):
            for r, region in enumerate(REGIONS):
                for c, name in enumerate(names):
                    for day in range(block):
                        sums  = total[day, m, :, r, c]
                        fair  = total_crps[day, m, :, r, c] if m < len(CASES) else np.full_like(sums[:2], np.nan)
                        every = fair.sum(axis=-1)
                        writer.writerow([model, region, name, day + 1, f"{rmse(sums.sum(axis=-1)):.5f}", f"{rmse(sums[:, 0]):.5f}", f"{every[1] / every[0]:.5f}", f"{fair[1, 0] / fair[0, 0]:.5f}"])

    # The answer of the study, on the whole ocean: do the observations beat linear interpolation, and their absence hurt?
    with open(path / "answer.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["variable", "layer", *[f"rmse {model}" for model in MODELS], "observations vs interpolation [%]", "observations vs no observation [%]"])
        for c, name in enumerate(names):
            for layer, levels in (("surface", slice(0, 1)), ("every level", slice(None))):
                values = [float(rmse(total[:, m, :, 0, c, levels].sum(axis=(0, -1)))) for m in range(len(MODELS))]
                change = [100 * (values[0] / values[k] - 1) for k in (2, 1)]
                writer.writerow([name, layer, *[f"{v:.5f}" for v in values], *[f"{v:+.1f}" for v in change]])

    # Error along the block, at the surface of the whole ocean
    for c, name in enumerate(names):
        fig, ax = plt.subplots(figsize=(4.5, 3.5), layout="constrained")
        plot_curves(ax, {model: rmse(total[:, m, :, 0, c, 0].T) for m, model in enumerate(MODELS)})
        ax.set_xlabel("Day of the block")
        ax.set_ylabel("RMSE at the surface")
        ax.legend(frameon=False)
        save(fig, path / "figures" / f"block-{name}.pdf")

    # Profiles of the error of the central day along the depth, per region, with the spread over the windows
    for r, region in enumerate(REGIONS):
        profiles = {model: rmse(decoded[:, center, m, :, r].swapaxes(0, 1)) for m, model in enumerate(MODELS)}
        save(plot_profiles(profiles, depths, names, "RMSE"), path / "figures" / f"profiles-{region.replace(' ', '-')}.pdf")

    # Maps of the surface error of the central day, and the example of a window
    lat, lon = coordinates("glorys", int(arrays["coarsening"][0]))
    step     = len(lon) // arrays["maps"].shape[-1]
    lat, lon = lat[::step].numpy(), lon[::step].numpy()
    count, squares = arrays["maps"].sum(axis=0)
    error = (squares / np.where(count > 0, count, np.nan)) ** 0.5
    fig = plot_fields({name: error[:, c] for c, name in enumerate(names)}, lon, lat, rows=[m.capitalize() for m in MODELS], projection=ccrs.PlateCarree(), metric="skill")
    save(fig, path / "figures" / "map-rmse-surface.pdf")
    fig = plot_fields({name: arrays["example"][0][:, c] for c, name in enumerate(names)}, lon, lat, rows=["Truth", *[m.capitalize() for m in MODELS]], projection=ccrs.PlateCarree())
    save(fig, path / "figures" / "example-surface.pdf")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Evaluate a trained processor on windows it was not trained on.")
    parser.add_argument("--run",        type=str, required=True,             help="Folder of the trained processor in PATH_MODELS.")
    parser.add_argument("--checkpoint", type=str, default="best-validation", help="Checkpoint of the run.")
    parser.add_argument("--split",      type=str, default="validation",      help="Split of the windows, validation or test.")
    parser.add_argument("--windows",    type=int, default=128,               help="Number of windows, evenly spread.")
    parser.add_argument("--members",    type=int, default=16,                help="Number of members drawn for each window.")
    parser.add_argument("--steps",      type=int, nargs="+", default=[1, 2, 4, 8], help="Numbers of evaluations of the processor to compare, the first one being decoded.")
    parser.add_argument("--task",       type=int, default=0,                 help="Index of the task among the parallel ones.")
    parser.add_argument("--tasks",      type=int, default=1,                 help="Number of parallel tasks, each with its own windows.")
    parser.add_argument("--aggregate",  action="store_true",                 help="Merge the files of the tasks into the tables and the figures (CPU).")

    # Launched by cluster/jobs/task.sbatch: a job array on GPUs for the scores, then a CPU job to aggregate
    args = parser.parse_args()
    if args.aggregate:
        aggregate(args.run, args.checkpoint)
    else:
        evaluate(args.run, args.checkpoint, args.split, args.windows, args.members, args.steps, args.task, args.tasks)
