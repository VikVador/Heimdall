r"""Launch the training of a processor with the improved MeanFlow: the states of a block of days given its blanket and its observations."""

import argparse
import math
import numpy as np
import os
import torch
import torch.distributed as dist
import traceback
import wandb

from datetime import date
from omegaconf import OmegaConf
from shaggy.dataloader import get_fixed_indices
from shaggy.distributed import setup_distributed
from shaggy.loss import loss_continuous_ranked_probability_score
from shaggy.tools import load_config, load_weights
from torch import Tensor

from heimdall.config import PATH_MODELS
from heimdall.data import DATASET_EXTENT
from heimdall.data.latents import LatentDataset, get_latent_datasets, get_ocean_fraction
from heimdall.model.autoencoders import AutoEncoder
from heimdall.model.meanflow import Velocity, loss_meanflow, sample, sample_times
from heimdall.model.processor import AlignedProcessor, date_features, explicit_attention
from heimdall.tools import load_configuration
from heimdall.training import train


# fmt: off
#
def build_model(config: dict, shapes: dict[str, tuple], device: torch.device) -> AlignedProcessor:
    r"""Build a processor from its configuration and the shapes of the latents.

    Arguments:
        config : Folders of the latents, common grid, block, blanket and widths of the processor.
        shapes : Shape of a day of latents of each source (C, [Z,] Y, X).
        device : Target device.

    Returns:
        model : Processor on the target device, with the ocean fraction of its latent grid.
    """

    state  = {"shape": shapes["glorys"], "extent": DATASET_EXTENT["glorys"]}
    obs    = {name: {"shape": shapes[name], "extent": DATASET_EXTENT[name]} for name in config["latents"] if name != "glorys"}
    grid   = {"shape": shapes[config["grid"]][-2:], "extent": DATASET_EXTENT[config["grid"]]}
    kwargs = {k: v for k, v in config.items() if k not in ("name", "latents", "grid", "shapes")}
    model  = AlignedProcessor(state, obs, grid, **kwargs)
    model.ocean.copy_(get_ocean_fraction(shapes["glorys"][1:]))

    return model.to(device)


def load_decoder(folder: str, dataset: LatentDataset, device: torch.device) -> tuple[AutoEncoder, Tensor]:
    r"""Load the autoencoder that encoded the states, to decode the states of the processor.

    Arguments:
        folder  : Folder of the latents of the states, the run and checkpoint of their autoencoder in PATH_MODELS.
        dataset : Dataset of the latents, with their statistics.
        device  : Target device.

    Returns:
        autoencoder : Autoencoder of the states, in evaluation mode.
        statistics  : Mean and standard deviation of each latent channel (2, C_z).
    """

    path        = PATH_MODELS / folder
    autoencoder = load_weights(AutoEncoder(**OmegaConf.to_container(load_config(path))), path, device=str(device)).eval()

    return autoencoder, torch.from_numpy(dataset.statistics["glorys"]).to(device)


@torch.no_grad()
def decode(autoencoder: AutoEncoder, statistics: Tensor, z: Tensor) -> Tensor:
    r"""Decode standardized latent states into standardized fields, one day at a time.

    Arguments:
        autoencoder : Autoencoder of the states.
        statistics  : Mean and standard deviation of each latent channel (2, C_z).
        z           : Standardized latent states (N, C_z, Z', Y', X').

    Returns:
        x : Standardized fields (N, C, Z, Y, X), in float32.
    """

    mean, std = statistics.view(2, 1, -1, 1, 1, 1)
    with torch.amp.autocast(device_type=z.device.type, dtype=torch.bfloat16):
        return torch.cat([autoencoder.decode(day[None]).float() for day in z * std + mean])


def prepare(batch: tuple, blanket: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor], Tensor]:
    r"""Split the windows of a batch into their block, their blanket, their observations and their date.

    Arguments:
        batch   : Windows of LatentDataset (states, observations, availability, dates).
        blanket : Number of known states C on each side of the block.
        device  : Target device.

    Returns:
        x_left  : States of the C days before the block (B, C, C_z, Z, Y, X).
        x       : States of the block (B, B_k, C_z, Z, Y, X).
        x_right : States of the C days after the block (B, C, C_z, Z, Y, X).
        y       : Latent observations and coverage of each source (B, B_k, C + 1, Y, X), 0 on a missing day.
        cond    : Date of the central day of the block (B, 4).
    """

    x, y, _, dates = batch
    x = x.to(device, non_blocking=True)
    y = {name: v.to(device, non_blocking=True) for name, v in y.items()}

    return x[:, :blanket], x[:, blanket:-blanket], x[:, -blanket:], y, date_features(dates[len(dates) // 2]).to(device)


def hide(y: dict[str, Tensor], probabilities: list[float], generator: torch.Generator) -> dict[str, Tensor]:
    r"""Hide observation sources of each window: every source given, none, or each source given with 1/2.

    Arguments:
        y             : Latent observations and coverage of each source (B, B_k, C + 1, Y, X).
        probabilities : Probabilities of giving every source, none, or a random part of them.
        generator     : Random generator of the process.

    Returns:
        y : Observations, the hidden sources being 0 with a coverage of 0 (as a day without observation).
    """

    # Security
    assert len(probabilities) == 3, f"ERROR - Three probabilities (all, none, part), got {probabilities}."

    if len(y) == 0:
        return y

    batch = len(next(iter(y.values())))
    case  = torch.multinomial(torch.tensor(probabilities, dtype=torch.float), batch, replacement=True, generator=generator)
    keep  = torch.rand(batch, len(y), generator=generator) < 0.5
    keep  = torch.where(case[:, None] == 2, keep, case[:, None] == 0)

    return {name: v * keep[:, i].to(v).view(-1, 1, 1, 1, 1) for i, (name, v) in enumerate(y.items())}


def velocity(model: torch.nn.Module, x_left: Tensor, x_right: Tensor, y: dict[str, Tensor], cond: Tensor, explicit: bool = False, precise: bool = False) -> Velocity:
    r"""Give the network of average velocities of the blocks of a batch, their blanket and observations being fixed.

    Arguments:
        model    : Processor, possibly wrapped by DDP.
        x_left   : States of the C days before the block (B, C, C_z, Z, Y, X).
        x_right  : States of the C days after the block (B, C, C_z, Z, Y, X).
        y        : Latent observations and coverage of each source (B, B_k, C + 1, Y, X), {} for none.
        cond     : Date of the central day of the block (B, 4).
        explicit : Whether the attention runs with explicit products, as the forward derivatives need.
        precise  : Whether the processor runs in float32 instead of bfloat16, as the finite differences need.

    Returns:
        network : Average velocity u(x_t, t, s) of the states of the block, in float32.
    """

    def network(x_t: Tensor, t: Tensor, s: Tensor) -> Tensor:
        r"""Compute the average velocity, autocast running the processor in bfloat16."""

        with torch.amp.autocast(device_type=x_t.device.type, dtype=torch.bfloat16, enabled=not precise):
            if explicit:
                with explicit_attention():
                    return model(x_t, t, s, x_left, x_right, y, cond).float()
            return model(x_t, t, s, x_left, x_right, y, cond).float()

    return network


def crps(x: Tensor, target: Tensor) -> Tensor:
    r"""Compute the fair CRPS of the members of a block, every day and channel together.

    Arguments:
        x      : Members of the block (B, E, B_k, C_z, Z, Y, X).
        target : States of the block (B, B_k, C_z, Z, Y, X).

    Returns:
        crps : Fair CRPS, averaged over every value (the absolute error for a single member).
    """

    if x.shape[1] == 1:
        return (x[:, 0] - target).abs().mean()

    return loss_continuous_ranked_probability_score(x.flatten(2, 3), target.flatten(1, 2))


def main(config: dict, run_id: str | None) -> None:
    r"""Train a processor with the improved MeanFlow.

    Arguments:
        config : Sections State, Training, Model and WandB of the configuration.
        run_id : Identifier shared by the jobs of a same training, a job resuming the last state of its run.
    """

    # RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT are set by the sbatch script
    distributed  = setup_distributed()
    rank, device = distributed[0], distributed[3]
    t            = config["Training"]
    config_model = config["Model"]
    blanket      = config_model["blanket"]

    datasets = get_latent_datasets(config_model["latents"], config_model["block"], blanket, t["period_training"], coverage=True)
    config_model = config_model | {"shapes": datasets[0].shapes}

    # Building the processor, or starting from a trained one (e.g. the one of the full fields for the swaths)
    model = build_model(config_model, datasets[0].shapes, device)
    if config["State"]["checkpoint_name"] is not None:
        model = load_weights(model, PATH_MODELS / config["State"]["checkpoint_name"], device=str(device))

    # The times and the hidden sources of each step are drawn from a different stream on every process
    generator = torch.Generator().manual_seed(int.from_bytes(os.urandom(4), "little"))

    def loss_training(model: torch.nn.Module, batch: tuple, update: int) -> Tensor:
        r"""Compute the loss of the improved MeanFlow of a batch, a part of its observations being hidden."""

        x_left, x, x_right, y, cond = prepare(batch, blanket, device)
        y    = hide(y, t["observation_probabilities"], generator)
        t_, s = (v.to(device) for v in sample_times(len(x), t["time_ratio"], t["time_mean"], t["time_std"], generator))

        # The forward derivatives go through the processor itself, not its distributed wrapper, with explicit
        # attention products; a finite difference ('derivative_step') replaces them by two usual passes in float32
        raw  = model.module if hasattr(model, "module") else model
        step = t.get("derivative_step")

        return loss_meanflow(
            velocity(model, x_left, x_right, y, cond), x, torch.randn_like(x), t_, s,
            power       = t["loss_power"],
            network_jvp = velocity(raw, x_left, x_right, y, cond, explicit=step is None, precise=step is not None),
            step        = step,
        )

    def members(model: torch.nn.Module, batch: tuple, count: int, observed: bool, seed: int) -> tuple[Tensor, Tensor]:
        r"""Draw members of the blocks of a batch from a fixed noise, with every observation or none."""

        x_left, x, x_right, y, cond = prepare(batch, blanket, device)
        network = velocity(model, x_left, x_right, y if observed else {}, cond)
        noise   = torch.Generator(device).manual_seed(seed)
        x_pred  = [sample(network, torch.randn(x.shape, device=device, generator=noise), t["steps_sampling"]) for _ in range(count)]

        return torch.stack(x_pred, dim=1), x

    def validation(model: torch.nn.Module, batch: tuple) -> dict[str, float]:
        r"""Compute the CRPS of the members of a batch, with every observation and with none, and of the linear interpolation."""

        # The noise of a window only depends on its date, the validation changing with the weights alone
        seed    = date.fromisoformat(batch[3][0][0]).toordinal()
        metrics = {}
        for name, observed in (("observations", True), ("no observation", False)):
            x_pred, x = members(model, batch, t["members_validation"], observed, seed)
            metrics[f"CRPS {name}"] = crps(x_pred, x).item()
            metrics[f"RMSE {name}"] = (x_pred.mean(dim=1) - x).square().mean().sqrt().item()

        x_left, x, x_right, _, _ = prepare(batch, blanket, device)
        guess = (model.module if hasattr(model, "module") else model).first_guess(x_left, x_right)

        return metrics | {
            "Loss"               : (metrics["CRPS observations"] + metrics["CRPS no observation"]) / 2,
            "CRPS interpolation" : (guess - x).abs().mean().item(),
            "RMSE interpolation" : (guess - x).square().mean().sqrt().item(),
        }

    # The surface of the central day of a few fixed validation windows, decoded and thinned to about 1000 longitudes,
    # shows the predictions improving along the training (first process only, the others returning nothing)
    snapshot = None
    if rank == 0 and config["State"]["saving"]:
        autoencoder, statistics = load_decoder(config_model["latents"]["glorys"], datasets[0], device)
        center  = config_model["block"] // 2
        thin    = lambda x: x[:, :, 0, :: math.ceil(x.shape[-1] / 1080), :: math.ceil(x.shape[-1] / 1080)].half().cpu().numpy()
        windows = [datasets[1][i] for i in get_fixed_indices(len(datasets[1]), t["samples_validation"])[: t["samples_snapshot"]]]
        batches = [(x[None], {k: v[None] for k, v in y.items()}, None, [[d] for d in dates]) for x, y, _, dates in windows]

        def snapshot(model: torch.nn.Module) -> dict[str, np.ndarray]:
            r"""Decode one member of the central day of the fixed windows, with every observation and with none."""

            fields = [
                decode(autoencoder, statistics, members(model, batch, 1, observed, 0)[0][0, 0, center][None])
                for batch in batches for observed in (True, False)
            ]

            fields = thin(torch.cat(fields))

            return {"prediction": fields.reshape(len(batches), 2, *fields.shape[1:])}

    name     = f"PRO_meanflow_{config_model['name']}_b{config_model['block']}c{blanket}_d{config_model['hid_channels']}"
    saved    = {k: v for k, v in config_model.items() if k != "name"}
    run_path = train(
        name, model, saved, datasets, loss_training, validation, snapshot,
        config["State"], t, config["WandB"], distributed, run_id,
    )

    # The references of the snapshots: the decoded true states (the floor of the autoencoder) and linear interpolation
    if snapshot is not None and not (run_path / "monitor" / "truth.npz").exists():
        truth, guess = [], []
        for batch in batches:
            x_left, x, x_right, _, _ = prepare(batch, blanket, device)
            truth.append(decode(autoencoder, statistics, x[0, center][None]))
            guess.append(decode(autoencoder, statistics, model.first_guess(x_left, x_right)[0, center][None]))
        np.savez(
            run_path / "monitor" / "truth.npz",
            truth         = thin(torch.cat(truth)),
            interpolation = thin(torch.cat(guess)),
            dates         = [batch[3][blanket + center][0] for batch in batches],
        )

    if distributed[4]:
        dist.destroy_process_group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Launch the training of a processor with the improved MeanFlow.")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to the .yml configuration, e.g. fake-l4.yml.")
    parser.add_argument("--run-id", type=str, default=None, help="Identifier shared by the jobs of a same training, given by cluster/jobs/resubmit.sh.")
    parser.add_argument("--index", type=int, default=0, help="Configuration of the grid search to train.")

    # Launched by cluster/jobs/train.sbatch, srun starting one process per GPU
    args   = parser.parse_args()
    config = load_configuration(args.config)[args.index]

    # A crash must end the job at once, for the next job to resume, whereas some threads would keep it alive until its time limit
    try:
        main(config, args.run_id)
    except BaseException:
        traceback.print_exc()
        wandb.finish(exit_code=1)
        os._exit(1)
