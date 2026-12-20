r"""Launch the training of the autoencoder of a modality, then its fine-tuning with the dynamic loss when asked."""

import argparse
import math
import numpy as np
import os
import re
import torch
import torch.distributed as dist
import traceback
import wandb

from collections.abc import Callable
from omegaconf import OmegaConf
from pathlib import Path
from shaggy.dataloader import get_fixed_indices
from shaggy.distributed import setup_distributed
from shaggy.loss import DynamicLoss
from shaggy.tools import load_config, load_weights
from torch import Tensor

from heimdall.config import PATH_MODELS
from heimdall.data import DATASET_VARIABLES
from heimdall.data.dataset import get_datasets
from heimdall.model.autoencoders import AutoEncoder, loss_masked
from heimdall.tools import load_configuration
from heimdall.training import train


# fmt: off
#
def load_matching(model: AutoEncoder, path: Path, device: torch.device) -> list[str]:
    r"""Load the weights of another autoencoder whose names and shapes match, the others keeping their initialization.

    Arguments:
        model  : Autoencoder to start from the weights of another one (e.g. the full resolution from the coarsened one).
        path   : Folder of the saved autoencoder.
        device : Target device.

    Returns:
        loaded : Names of the tensors loaded.
    """

    weights = torch.load(path / "model.pth", map_location=device, weights_only=True)
    own     = model.state_dict()

    # The stages of a decoder are numbered from its deepest level: those of a shallower decoder are shifted, each
    # level keeping its place from the surface
    stages = lambda state: 1 + max(int(m[1]) for k in state if (m := re.search(r"decoder\.ascent\.(\d+)\.", k)))
    shift  = stages(own) - stages(weights)
    rename = lambda key: re.sub(r"(decoder\.ascent\.)(\d+)", lambda m: f"{m[1]}{int(m[2]) + shift}", key)

    weights = {rename(k): v for k, v in weights.items()}
    weights = {k: v for k, v in weights.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(weights, strict=False)

    return list(weights)


def build_model(config_model: dict, config_state: dict, device: torch.device) -> tuple[AutoEncoder, dict]:
    r"""Build an autoencoder from its architecture, or from a saved autoencoder to train further.

    Arguments:
        config_model : Modality, coarsening and architecture of the encoder, the decoder being its mirror up to the
                       changes of its 'decoder' key.
        config_state : Checkpoint of the autoencoder to train further (its architecture replacing config_model), or
                       initial weights loaded where they fit the architecture of config_model, frozen when asked
                       ('freeze'): only the other weights are then trained, e.g. new stages and a new head.
        device       : Target device.

    Returns:
        model  : Autoencoder on the target device.
        config : Constructor kwargs of the autoencoder (encoder and decoder).
    """

    checkpoint, freeze = config_state["checkpoint_name"], config_state.get("freeze", False)
    if checkpoint is not None and not freeze:
        config = OmegaConf.to_container(load_config(PATH_MODELS / checkpoint))
        model  = load_weights(AutoEncoder(**config), PATH_MODELS / checkpoint, device=str(device))
    else:
        encoder = {key: value for key, value in config_model.items() if key != "decoder"}
        config  = {"encoder": encoder, "decoder": encoder | dict(config_model.get("decoder") or {})}
        model   = AutoEncoder(**config).to(device)
        if config_state.get("initial_weights") is not None:
            loaded = load_matching(model, PATH_MODELS / config_state["initial_weights"], device)
            print(f"Loaded {len(loaded)} of {len(model.state_dict())} tensors from {config_state['initial_weights']}, frozen: {freeze}.", flush=True)

            # A frozen weight keeps no gradient: the layers before the first trained one keep no activation either
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(not (freeze and name in loaded))

        # The fine-tuning of a partly frozen autoencoder keeps the same frozen weights, with the values of its training
        if checkpoint is not None:
            model = load_weights(model, PATH_MODELS / checkpoint, device=str(device))

    # Gradient checkpointing only changes the memory, not the weights
    if config_model.get("checkpointing") is not None:
        for module in model.modules():
            if hasattr(module, "checkpointing"):
                module.checkpointing = config_model["checkpointing"]
        config["encoder"]["checkpointing"] = config["decoder"]["checkpointing"] = config_model["checkpointing"]

    return model, config


def forward(model: torch.nn.Module, batch: tuple, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    r"""Encode and decode the fields of a batch.

    Arguments:
        model  : Autoencoder, possibly wrapped by DDP.
        batch  : Single days of the modality from HeimdallDataset (fields, mask, dates).
        device : Target device.

    Returns:
        x_hat : Reconstructed fields (B, C, [Z,] Y, X), in float32.
        x     : True fields (B, C, [Z,] Y, X).
        mask  : Points with a value (sea, observed that day), boolean of the shape of x.
    """

    x, mask, _ = batch
    x    = x[:, 0].to(device, non_blocking=True)
    mask = mask[:, 0].to(device, non_blocking=True)

    # The fields stay in float32 for the loss, autocast running the network in bfloat16: its inputs are given in
    # bfloat16 at once, as its first convolution would turn them, which halves the memory of the first layers
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
        x_hat, _ = model(x.bfloat16().contiguous(memory_format=torch.channels_last if x.dim() == 4 else torch.channels_last_3d))

    return x_hat.float(), x, mask


def main(config: dict, run_id: str | None) -> None:
    r"""Train the autoencoder of a modality (Training), then fine-tune its best weights (Finetune) when given.

    Arguments:
        config : Sections State, Training, Model and WandB of the configuration, and Finetune (the values of the
                 fine-tuning that differ from the training).
        run_id : Identifier shared by the jobs of a same training, a job resuming the last state of its run.
    """

    # RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT are set by the sbatch script
    distributed     = setup_distributed()
    rank, device    = distributed[0], distributed[3]
    config_model    = config["Model"]
    config_state    = config["State"]
    modality        = config_model["modality"]
    variables       = DATASET_VARIABLES[modality]
    fresh_noise     = config["Training"].get("fresh_noise", False)
    dataset, dataset_validation, _ = get_datasets(modality, coarsening=config_model["coarsening"], fresh_noise=fresh_noise)

    phases = [("", config["Training"])]
    if "Finetune" in config:
        assert config_state["saving"], "ERROR - The fine-tuning starts from the saved weights of the training: set 'saving'."
        phases.append(("_ft", config["Training"] | config["Finetune"]))

    for suffix, t in phases:

        # Security
        assert t["loss"] in ("masked", "dynamic"), f"ERROR - The loss must be 'masked' or 'dynamic', got {t['loss']}."

        model, config_saved = build_model(config_model, config_state, device)
        spatial             = len(model.shape)

        # The convolutions run faster in bfloat16 with the channels last, a layout of the training only: the shapes
        # do not change, and a saved autoencoder loads back with the usual layout (sharded weights keep the usual one)
        memory_format = torch.channels_last if spatial == 2 else torch.channels_last_3d
        for parameter in model.parameters():
            if parameter.dim() == spatial + 2 and not t["sharding"]:
                parameter.data = parameter.data.contiguous(memory_format=memory_format)

        # The network is compiled at its first batch, its normalizations and activations fused around the convolutions
        if t["compile"]:
            model.compile()

        # The dynamic loss of Samudra 2 weighs each variable (and level) as the inverse of its error
        modules = {}
        if t["loss"] == "dynamic":
            shape   = (len(variables), *model.shape[: spatial - 2])
            modules = {"dynamic": DynamicLoss(shape, t["dynamic_window"], t["dynamic_cap"]).to(device)}

        def loss_training(model: torch.nn.Module, batch: tuple, update: int, modules: dict = modules) -> Tensor:
            r"""Compute the training loss of a batch, over the points with a value."""

            x_hat, x, mask = forward(model, batch, device)
            if "dynamic" in modules:
                # A point counts when every day of the batch has a value there (the land, for GLORYS)
                return modules["dynamic"](x_hat, x, mask.all(dim=0, keepdim=True))

            return loss_masked(x_hat, x, mask)

        def validation(model: torch.nn.Module, batch: tuple) -> dict[str, float]:
            r"""Compute the mean squared error of a batch and the error of each variable, the same in every phase."""

            x_hat, x, mask = forward(model, batch, device)
            dims = [0, *range(2, x.dim())]
            rmse = (((x_hat - x).square() * mask).sum(dim=dims) / mask.sum(dim=dims).clamp(min=1)).sqrt()

            return {"Loss": loss_masked(x_hat, x, mask).item()} | {
                f"RMSE {v} [std]": r.item() for v, r in zip(variables, rmse, strict=True)
            }

        # The surface of a few fixed validation days, thinned to about 1000 longitudes, shows the reconstructions
        # improving along the training
        days   = get_fixed_indices(len(dataset_validation), t["samples_validation"])[: t["samples_snapshot"]]
        thin   = lambda x: x[(slice(None), slice(None), 0)[: x.dim() - 2]][..., :: math.ceil(x.shape[-1] / 1080), :: math.ceil(x.shape[-1] / 1080)]
        fields = [dataset_validation[i] for i in days]

        def snapshot(model: torch.nn.Module, fields: list = fields, thin: Callable = thin) -> dict[str, np.ndarray]:
            r"""Reconstruct the fixed days, one at a time."""

            x_hat = [thin(forward(model, (x[None], mask[None], dates), device)[0]) for x, mask, dates in fields]

            return {"reconstruction": torch.cat(x_hat).half().cpu().numpy()}

        name     = f"AE_{modality}_c{config_model['coarsening']}_lc{model.lat_channels}{suffix}"
        run_path = train(
            name, model, config_saved, [dataset, dataset_validation], loss_training, validation, snapshot,
            config_state, t, config["WandB"], distributed, run_id, modules,
        )

        # The truth of the snapshots, standardized as them, with the points without value as NaN
        if rank == 0 and config_state["saving"] and not (run_path / "monitor" / "truth.npz").exists():
            truth = torch.stack([torch.where(mask[0], x[0], torch.nan) for x, mask, _ in fields])
            np.savez(run_path / "monitor" / "truth.npz", truth=thin(truth).half().numpy(), dates=[dates[0] for _, _, dates in fields], variables=variables)

        # The fine-tuning starts from the best weights of the training, with a new optimizer
        config_state = config_state | {"checkpoint_name": f"{run_path.name}/best-validation", "resume_optimizer": False}
        if not config_state.get("freeze", False):
            config_state["initial_weights"] = None

    if distributed[4]:
        dist.destroy_process_group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Launch the training of the autoencoder of a modality.")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to the .yml configuration, e.g. observations/fake-l4-thetao.yml.")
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
