r"""Sample a long trajectory of latent ocean states by blocked Gibbs sampling (GiBBS), decode it and animate its surface.

The first and last states of the trajectory are the known GLORYS states; every state in between is drawn again, block
after block, by the processor given its blanket and the observations of its days. The trajectories start from the
linear interpolation between the two ends. The scores of every cycle, in the latent space, are saved along the way.
"""

import argparse
import cartopy.crs as ccrs
import importlib.util
import matplotlib.pyplot as plt
import numpy as np
import torch

from albus.figures import gif, plot_fields, render
from albus.metrics import continuous_ranked_probability_score
from omegaconf import OmegaConf
from pathlib import Path
from shaggy.tools import load_config, load_weights
from torch import Tensor

from heimdall.config import PATH_MODELS
from heimdall.data import DATASET_VARIABLES
from heimdall.data.dataset import HeimdallDataset
from heimdall.data.latents import LatentDataset
from heimdall.diagnostics import NAMES, coordinates, fix_colors, pad_frames, thin
from heimdall.model.meanflow import sample
from heimdall.model.processor import date_features
from heimdall.sampling import gibbs_sampling

# The functions of the training script (its folder is not a package): model, decoder and average velocity
SPEC = importlib.util.spec_from_file_location("train", Path(__file__).parent / "train.py")
train = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train)


# fmt: off
#
@torch.no_grad()
def main(run: str, checkpoint: str, split: str, start: str, days: int, members: int, cycles: int, steps: int) -> None:
    r"""Sample, score, decode and animate trajectories of a processor.

    Arguments:
        run        : Folder of the trained processor in PATH_MODELS.
        checkpoint : Checkpoint of the run.
        split      : Split of the trajectory, 'validation' or 'test'.
        start      : Date 'YYYY-MM-DD' of the first known state.
        days       : Number of states drawn between the two known ends.
        members    : Number of trajectories E.
        cycles     : Number of Gibbs cycles T.
        steps      : Number of evaluations of the processor for each draw of a block.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    config         = OmegaConf.to_container(load_config(PATH_MODELS / run / checkpoint))
    block, blanket = config["block"], config["blanket"]
    model          = load_weights(train.build_model(config, config["shapes"], device), PATH_MODELS / run / checkpoint, device=str(device)).eval()

    # Security
    assert members >= 2, f"ERROR - The fair CRPS needs at least 2 members, got {members}."
    assert days % block == 0, f"ERROR - The {days} drawn days must split into blocks of {block}."

    # Every window of the split, found by the date of its first day
    data   = LatentDataset(config["latents"], split, block, blanket, coverage=True)
    window = {data.dates[s]: i for i, s in enumerate(data.starts)}
    first  = data.dates.index(start)
    dates  = data.dates[first : first + days + 2 * blanket]
    assert len(dates) == days + 2 * blanket, f"ERROR - The split ends before the {days} days after {start}."

    def state(index: int) -> Tensor:
        r"""Read the true state of a day of the split, from the first window that holds it."""

        for k in range(block + 2 * blanket):
            if index >= k and data.dates[index - k] in window:
                return data[window[data.dates[index - k]]][0][k]

        raise ValueError(f"ERROR - No window holds the day {data.dates[index]}.")

    truth = torch.stack([state(first + t) for t in range(len(dates))]).to(device)

    def sampler(starts: list[int], left: Tensor, right: Tensor) -> Tensor:
        r"""Draw each block of each trajectory given its blanket and the observations of its days."""

        drawn = []
        for n, s in enumerate(starts):
            _, y, _, _ = data[window[dates[s - blanket]]]
            y       = {k: v[None].expand(members, *v.shape).to(device) for k, v in y.items()}
            cond    = date_features([dates[s + block // 2]] * members).to(device)
            network = train.velocity(model, left[:, n], right[:, n], y, cond)
            drawn.append(sample(network, torch.randn(members, block, *truth.shape[1:], device=device), steps))

        return torch.stack(drawn, dim=1)

    # The chains start from the linear interpolation between the known ends
    weights = torch.linspace(0, 1, len(dates), device=device).view(-1, *[1] * (truth.dim() - 1))
    x       = (1 - weights) * truth[:1] + weights * truth[-1:]
    x[:blanket], x[-blanket:] = truth[:blanket], truth[-blanket:]
    x       = x[None].repeat(members, *[1] * truth.dim())
    inner   = slice(blanket, -blanket)
    scores  = []

    def callback(cycle: int, x: Tensor) -> None:
        r"""Score the trajectories of a cycle against the true states, in the latent space."""

        crps = continuous_ranked_probability_score(truth[inner], x[:, inner], "E T C Z Y X", "E", "T C Z Y X").item()
        rmse = (x[:, inner].mean(dim=0) - truth[inner]).square().mean().sqrt().item()
        scores.append((cycle, crps, rmse))
        print(f"Cycle {cycle:3d} | CRPS {crps:.4f} | RMSE of the mean {rmse:.4f}", flush=True)

    callback(0, x)
    x = gibbs_sampling(x, sampler, block, blanket, cycles, callback=callback)

    path = PATH_MODELS / run / "trajectories" / f"{start}_{days}"
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "latents.npz", dates=np.array(dates), members=x.half().cpu().numpy(), truth=truth.half().cpu().numpy(), scores=np.array(scores))

    # Surface of GLORYS, of the decoded true latents and of the first trajectory, in the units of the variables
    autoencoder, statistics = train.load_decoder(config["latents"]["glorys"], data, device)
    coarsening = autoencoder.encoder.coarsening
    glorys     = HeimdallDataset(dates[0], dates[-1], "glorys", coarsening=coarsening)
    mean, std  = glorys.mean.to(device), glorys.std.to(device)
    lat, lon   = coordinates("glorys", coarsening)
    step       = len(lon) // thin(lon[None]).shape[-1]
    names      = [NAMES[v] for v in DATASET_VARIABLES["glorys"]]

    # Every frame takes the colours of the first day
    frames, limits = [], None
    for t, date in enumerate(dates):
        field, mask = (v.to(device) for v in glorys.preprocess(date))
        rows        = [field, *train.decode(autoencoder, statistics, torch.stack([truth[t], x[0, t]]))]
        rows        = thin(torch.stack([torch.where(mask, v * std + mean, torch.nan)[:, 0] for v in rows])).cpu().numpy()
        fig         = plot_fields({name: rows[:, c] for c, name in enumerate(names)}, lon[::step].numpy(), lat[::step].numpy(), rows=["GLORYS", "Reconstruction", "GiBBS"], projection=ccrs.PlateCarree())
        limits = fix_colors(fig, limits)
        frames.append(render(fig))
        plt.close(fig)

    gif(pad_frames(frames), path / "surface.gif")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Sample, decode and animate trajectories by blocked Gibbs sampling.")
    parser.add_argument("--run",        type=str, required=True,             help="Folder of the trained processor in PATH_MODELS.")
    parser.add_argument("--checkpoint", type=str, default="best-validation", help="Checkpoint of the run.")
    parser.add_argument("--split",      type=str, default="validation",      help="Split of the trajectory, validation or test.")
    parser.add_argument("--start",      type=str, default="2022-08-01",      help="Date of the first known state.")
    parser.add_argument("--days",       type=int, default=30,                help="Number of states drawn between the known ends.")
    parser.add_argument("--members",    type=int, default=4,                 help="Number of trajectories.")
    parser.add_argument("--cycles",     type=int, default=16,                help="Number of Gibbs cycles.")
    parser.add_argument("--steps",      type=int, default=1,                 help="Number of evaluations of the processor for each draw of a block.")

    # Launched by cluster/jobs/task.sbatch on one GPU
    args = parser.parse_args()
    main(args.run, args.checkpoint, args.split, args.start, args.days, args.members, args.cycles, args.steps)
