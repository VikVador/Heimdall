r"""Training loop shared by the autoencoders and the processors: chained jobs, fixed validation, stopping, monitoring."""

__all__ = [
    "averaged_weights",
    "get_scheduler",
    "has_converged",
    "save_model",
    "train",
]

import csv
import math
import numpy as np
import time
import torch
import torch.distributed as dist
import wandb

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from omegaconf import OmegaConf
from pathlib import Path
from shaggy.distributed import reduce_mean
from shaggy.optimizers.gradients import safe_gradient_step
from shaggy.optimizers.soap import SOAP
from shaggy.schedulers import warmup_cosine_decay
from shaggy.training import load_state, save_state
from torch import Tensor
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset
from typing import Any

from heimdall.config import PATH_MODELS
from heimdall.data.dataloader import get_dataloaders
from heimdall.tools import generate_run_name, get_wandb_hyperparameters


def has_converged(history: Sequence[float], window: int, threshold: float) -> bool:
    r"""Determine if a validation loss stopped improving: no new minimum, or last values within a fraction of their mean.

    Arguments:
        history   : Validation losses, from the oldest to the newest.
        window    : Number of last losses considered.
        threshold : Largest relative variation (max - min) / mean of losses that stopped moving, e.g. 0.005.

    Returns:
        converged : Whether the training can stop.
    """

    # Security
    assert window > 1, f"ERROR - window must be > 1, got {window}."
    assert threshold > 0, f"ERROR - threshold must be > 0, got {threshold}."

    if len(history) < window:
        return False

    last = np.asarray(history[-window:])

    # A loss without a new minimum over the window got worse, e.g. by overfitting, the best weights being kept
    if min(history) < last.min():
        return True

    return bool((last.max() - last.min()) / abs(last.mean()) < threshold)


def get_scheduler(
    optimizer: torch.optim.Optimizer, config_training: dict[str, Any]
) -> torch.optim.lr_scheduler.LambdaLR:
    r"""Build the learning rate schedule of a training, a linear warm-up followed by a decay.

    Arguments:
        optimizer       : Optimizer whose learning rate is scheduled.
        config_training : Schedule ('cosine' or 'inverse_sqrt'), learning rates, warm-up and its other steps.

    Returns:
        scheduler : Learning rate scheduler, stepped once per update.
    """

    t = config_training
    schedule = t.get("schedule", "cosine")

    # Security
    assert schedule in ("cosine", "inverse_sqrt"), f"ERROR - Unknown schedule {schedule}."

    if schedule == "cosine":
        return warmup_cosine_decay(
            optimizer=optimizer,
            lr_start=t["learning_rate_start"],
            lr_peak=t["learning_rate_peak"],
            lr_end=t["learning_rate_end"],
            warmup_steps=t["warmup_steps"],
            total_steps=t["steps_update"],
        )

    # The schedule of EDM2: the peak is kept until the reference update, then decays as its inverse square root
    start = t["learning_rate_start"] / t["learning_rate_peak"]
    warmup, reference = max(1, t["warmup_steps"]), t["reference_steps"]

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (start + (1 - start) * min(1.0, step / warmup))
        / math.sqrt(max(step / reference, 1.0)),
    )


@contextmanager
def averaged_weights(
    parameters: Sequence[Tensor], average: Sequence[Tensor] | None
) -> Iterator[None]:
    r"""Give a model its averaged weights (EMA) for the time of a block, then its own weights back.

    Arguments:
        parameters : Trained parameters of the model.
        average    : Averages of these parameters, or None to keep the weights of the model.
    """

    if average is None:
        yield
        return

    backup = [p.detach().clone() for p in parameters]
    with torch.no_grad():
        for p, a in zip(parameters, average, strict=True):
            p.copy_(a)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, b in zip(parameters, backup, strict=True):
                p.copy_(b)


def weights(model: torch.nn.Module) -> dict[str, Tensor]:
    r"""Gather the weights of a model, whole on every process even when the model is sharded between the GPUs.

    Arguments:
        model : Model, possibly sharded.

    Returns:
        weights : State of the model, without the prefixes of a compiled model.
    """

    state = {
        k: v.full_tensor() if isinstance(v, DTensor) else v for k, v in model.state_dict().items()
    }

    return {k.removeprefix("_orig_mod."): v for k, v in state.items()}


def save_model(weights: dict[str, Tensor], config: dict[str, Any], path: Path) -> None:
    r"""Save the weights and the configuration of a model in a folder, as shaggy.tools.save.

    Arguments:
        weights : State of the model.
        config  : Configuration of the model.
        path    : Target folder.
    """

    path.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, path / "config.yml")
    torch.save(weights, path / "model.pth")


def train(
    name: str,
    model: torch.nn.Module,
    config: dict[str, Any],
    datasets: Sequence[Dataset],
    loss_training: Callable[[torch.nn.Module, Any, int], Tensor],
    validation: Callable[[torch.nn.Module, Any], dict[str, float]],
    snapshot: Callable[[torch.nn.Module], dict[str, np.ndarray]] | None,
    config_state: dict[str, Any],
    config_training: dict[str, Any],
    config_wandb: dict[str, Any],
    distributed: tuple[int, int, int, torch.device, bool],
    run_id: str | None = None,
    modules: dict[str, torch.nn.Module] | None = None,
) -> Path:
    r"""Train a model until its time budget, its last update or the convergence of its validation loss.

    A job stopped by its time limit or a crash resumes from the last state of its run (model, optimizer, scheduler,
    counters), the jobs of a training sharing their run_id. A training already finished returns at once.

    Arguments:
        name            : Descriptive name of the model, e.g. 'AE_glorys_c4_lc128', completed by a hash.
        model           : Model on its device, with its initial weights.
        config          : Configuration of the model, saved with its weights.
        datasets        : Training and validation datasets.
        loss_training   : Computes the loss of a training batch from the model, the batch and the update.
        validation      : Computes the metrics of a validation batch, 'Loss' being the validation loss; the
                          training stops once every metric of 'stopping_metrics' ('Loss' alone if not given)
                          stopped moving.
        snapshot        : Computes small arrays to follow the training (e.g. the reconstruction of fixed days),
                          saved at each validation, or None.
        config_state    : Saving option, checkpoint the model comes from and whether its optimizer is resumed.
        config_training : Batch sizes, steps, stopping rule, time budget, optimizer, learning rate schedule and
                          decay of the averaged weights (EMA), which are the ones validated and saved as the best.
        config_wandb    : Weights & Biases entity, project and mode.
        distributed     : Rank, local rank, number of processes, device and distributed flag (setup_distributed).
        run_id          : Identifier shared by the jobs of a same training.
        modules         : Other modules with a state to save and resume with the training (e.g. a dynamic loss).

    Returns:
        run_path : Folder of the run, holding last/, best-validation/ and monitor/.
    """

    rank, local_rank, world_size, device, is_distributed = distributed
    t, modules = config_training, modules or {}
    saving, checkpoint_name = config_state["saving"], config_state["checkpoint_name"]

    # Security
    # Each GPU reads its share of the fixed validation, whole batches only: any other number would drop samples
    samples_per_step = t["batch_size_per_gpu"] * world_size
    assert t["samples_validation"] % samples_per_step == 0, (
        f"ERROR - samples_validation must be a multiple of {samples_per_step}, got {t['samples_validation']}."
    )
    assert t["optimizer"] in ("soap", "adamw"), f"ERROR - Unknown optimizer {t['optimizer']}."
    assert not (t.get("sharding", False) and world_size > 1 and t["optimizer"] == "soap"), (
        "ERROR - SOAP does not run on sharded weights (FSDP): use 'adamw' with 'sharding'."
    )

    # The jobs of a same training share the name of their run
    previous = None if checkpoint_name is None else Path(checkpoint_name).parts[0]
    run_name = generate_run_name(name, previous, run_id)
    run_path = PATH_MODELS / run_name
    monitor = run_path / "monitor"

    # A job restarted after a crash or a time limit resumes exactly where its run stopped
    state_path = run_path / "last" / "state.pt"
    state = None
    if state_path.exists():
        state = load_state(state_path, device)
        if state["finished"]:
            return run_path
        model.load_state_dict(
            torch.load(run_path / "last" / "model.pth", map_location=device, weights_only=True)
        )
    elif checkpoint_name is not None and config_state["resume_optimizer"]:
        state = load_state(PATH_MODELS / checkpoint_name / "state.pt", device) | {
            "finished": False
        }
    model.train()

    if rank == 0:
        wandb.init(
            **config_wandb,
            name=run_name,
            id=run_name,
            resume="allow",
            config={
                "State": config_state,
                "Training": config_training,
                "Model": config,
                "Hyperparameters": get_wandb_hyperparameters({**config_training, **config}),
            },
        )
        wandb.log({
            "Informations/Trainable Parameters [M]": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            / 1e6
        })
        wandb.define_metric("*", step_metric="Informations/Steps Update")
    else:
        wandb.init(mode="disabled")

    # The updates redone after a resume are not logged again, so that the curves continue from their last point
    update_logged = wandb.run.summary.get("Informations/Steps Update", 0) if rank == 0 else 0

    steps_accumulation = max(1, math.ceil(t["batch_size_per_step"] / samples_per_step))
    optimizer_step = 0 if state is None else state["optimizer_step"]

    dataloader_training, dataloader_validation = get_dataloaders(
        batch_size=t["batch_size_per_gpu"],
        num_workers=t["num_workers"],
        prefetch_factor=t["prefetch_factor"],
        batches=[(t["steps_update"] - optimizer_step) * steps_accumulation, None],
        shuffle=[True, False],
        infinite=[True, False],
        rank=rank,
        world_size=world_size,
        is_distributed=is_distributed,
        samples_validation=t["samples_validation"],
        seed=optimizer_step,
        datasets=datasets,
    )

    # The model is copied on every GPU (DDP), or its weights, gradients and optimizer are split between them (FSDP)
    sharding = t.get("sharding", False)
    if is_distributed and sharding:
        model = fully_shard(model)
    elif is_distributed:
        ddp_kwargs = (
            {"device_ids": [local_rank], "output_device": local_rank}
            if device.type == "cuda"
            else {}
        )
        model = DDP(
            model,
            broadcast_buffers=False,
            find_unused_parameters=t.get("unused_parameters", False),
            **ddp_kwargs,
        )
    raw_model = model.module if isinstance(model, DDP) else model

    # Frozen parameters are neither updated nor averaged
    names = [
        k.removeprefix("_orig_mod.") for k, p in raw_model.named_parameters() if p.requires_grad
    ]
    parameters = [p for p in raw_model.parameters() if p.requires_grad]

    if t["optimizer"] == "soap":
        optimizer = SOAP(
            parameters,
            lr=t["learning_rate_peak"],
            weight_decay=t["weight_decay"],
            max_precond_size=1024,
        )
    else:
        optimizer = torch.optim.AdamW(
            parameters,
            lr=t["learning_rate_peak"],
            betas=(0.9, 0.95),
            weight_decay=t["weight_decay"],
        )
    scheduler = get_scheduler(optimizer, t)

    # The exponential moving average of the weights, validated and saved as the best weights of the run
    decay = t.get("ema_decay")
    average = None if decay is None else [p.detach().clone() for p in parameters]
    if average is not None and state_path.exists():
        saved = torch.load(run_path / "last" / "ema.pth", map_location=device, weights_only=True)
        with torch.no_grad():
            for name, a in zip(names, average, strict=True):
                full = saved[name].to(a.dtype)
                a.copy_(
                    distribute_tensor(full, a.device_mesh, a.placements)
                    if isinstance(a, DTensor)
                    else full
                )

    # The learning rate schedule, the moments of the optimizer and the other states come back with a state
    if state is not None:
        optimizer.load_state_dict(
            state["optimizer"]
            if not sharding
            else load_state(state_path.with_name(f"optimizer-{rank}.pt"), device)
        )
        scheduler.load_state_dict(state["scheduler"])
        for key, module in modules.items():
            module.load_state_dict(state[key])

    loss_accumulator, loss_logging, loss_window, updates_window = 0.0, 0.0, 0.0, 0
    metrics_stopping = t.get("stopping_metrics") or ["Loss"]
    history = {k: [] for k in metrics_stopping} if state is None else state["history"]

    # The validations of the updates redone after a resume are written again: their first rows are removed
    if rank == 0 and (monitor / "losses.csv").exists():
        with open(monitor / "losses.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        with open(monitor / "losses.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(row for row in rows if int(row["update"]) <= optimizer_step)
    loss_validation_best = float("inf") if state is None else state["loss_validation_best"]

    # The training time is summed over the jobs of a run, the training stopping once it reaches its budget
    time_previous = 0.0 if state is None else state["training_time"]

    if is_distributed:
        dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)

    clock = time_start = time.time()
    for step, batch in enumerate(dataloader_training):
        loss = loss_training(model, batch, optimizer_step) / steps_accumulation
        loss_accumulator += loss.item()

        # The gradients are only synchronized at the last step of the accumulation
        is_last_accumulation = (step + 1) % steps_accumulation == 0
        if isinstance(model, DDP) and not is_last_accumulation:
            with model.no_sync():
                loss.backward()
        else:
            loss.backward()
        del batch, loss

        if not is_last_accumulation:
            continue

        gradient_norm = safe_gradient_step(optimizer=optimizer, grad_clip=1.0)
        if isinstance(gradient_norm, DTensor):
            gradient_norm = gradient_norm.full_tensor()
        gradient_norm = gradient_norm.item()
        loss_logging += loss_accumulator
        loss_window += loss_accumulator
        updates_window += 1
        loss_step = loss_accumulator
        loss_accumulator = 0.0
        optimizer_step += 1
        scheduler.step()

        # The average follows the weights closely during the first updates, then at its decay
        if average is not None:
            rate = min(decay, (1 + optimizer_step) / (10 + optimizer_step))
            with torch.no_grad():
                for a, p in zip(average, parameters, strict=True):
                    a.lerp_(p, 1 - rate)

        # Logging to console if not using WandB, with the time and the memory of an update
        if config_wandb["mode"] == "disabled" and rank == 0:
            memory = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(
                f"Step {optimizer_step:6d} | Loss: {loss_step:.4f} | ∇: {gradient_norm:.4f} | {time.time() - clock:.2f} s | {memory:.1f} GB",
                flush=True,
            )
            clock = time.time()

        if optimizer_step % t["steps_logging"] == 0:
            loss_mean = loss_logging / t["steps_logging"]
            loss_logging = 0.0
            if is_distributed:
                loss_mean = reduce_mean(loss_mean, device)
            if rank == 0 and optimizer_step > update_logged:
                wandb.log({
                    "Training/Loss": loss_mean,
                    "Informations/Steps Update": optimizer_step,
                    "Informations/Gradient Norm": gradient_norm,
                    "Informations/Learning Rate": scheduler.get_last_lr()[0],
                })

        # Validation, on the same samples each time
        stop = False
        if optimizer_step % t["steps_validation"] == 0:
            model.eval()
            metrics = {}
            # Compiled without gradients, the autoencoders give wrong outputs on H200: the validation runs uncompiled
            eager = torch.compiler.set_stance("force_eager")
            with torch.no_grad(), averaged_weights(parameters, average), eager:
                for batch in dataloader_validation:
                    for key, value in validation(model, batch).items():
                        metrics[key] = metrics.get(key, 0.0) + float(value) / len(
                            dataloader_validation
                        )
                arrays = None if snapshot is None else snapshot(model)
            model.train()

            # The training loss of one batch is noisy, its mean since the last validation is what gets compared
            metrics["Loss training"] = loss_window / updates_window
            loss_window, updates_window = 0.0, 0

            # Every process reads the same reduced values, so that they all take the same decisions
            time_training = time_previous + time.time() - time_start
            if is_distributed:
                metrics = {k: reduce_mean(v, device) for k, v in metrics.items()}
                time_training = reduce_mean(time_training, device)

            loss_validation = metrics["Loss"]
            for key in metrics_stopping:
                history[key].append(metrics[key])
            is_best = loss_validation < loss_validation_best
            loss_validation_best = min(loss_validation_best, loss_validation)

            # The best weights of a run are its averaged ones, written while the model holds them
            if saving and is_best:
                with averaged_weights(parameters, average):
                    state_model = weights(raw_model)
                    if rank == 0:
                        save_model(state_model, config, run_path / "best-validation")

            if rank == 0:
                if config_wandb["mode"] == "disabled":
                    print({k: round(v, 5) for k, v in metrics.items()}, flush=True)
                if optimizer_step >= update_logged:
                    wandb.log({
                        **{f"Validation/{k}": v for k, v in metrics.items()},
                        "Informations/Training Time [h]": time_training / 3600,
                        "Informations/Steps Update": optimizer_step,
                    })

                # The losses and the snapshots are also kept on disk, for the live monitoring of the training
                if saving:
                    monitor.mkdir(parents=True, exist_ok=True)
                    row = {"update": optimizer_step, "hours": time_training / 3600, **metrics}
                    new = not (monitor / "losses.csv").exists()
                    with open(monitor / "losses.csv", "a", newline="") as file:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        if new:
                            writer.writeheader()
                        writer.writerow(row)
                    if arrays is not None:
                        np.savez(monitor / f"{optimizer_step:08d}.npz", **arrays)

            # The training stops once its validation loss stopped moving, or at the end of its time budget
            stop = t["stopping_window"] is not None and all(
                has_converged(values, t["stopping_window"], t["stopping_threshold"])
                for values in history.values()
            )
            stop = stop or (
                t["time_budget"] is not None and time_training >= t["time_budget"] * 3600
            )

        # Everything needed to resume from this exact update, also written at the very end
        is_last = stop or optimizer_step == t["steps_update"]
        if saving and (optimizer_step % t["steps_checkpoint"] == 0 or is_last):
            state_model = weights(raw_model)
            if average is not None:
                with averaged_weights(parameters, average):
                    state_average = weights(raw_model)
                    if rank == 0:
                        (run_path / "last").mkdir(parents=True, exist_ok=True)
                        torch.save(state_average, run_path / "last" / "ema.pth")
            if sharding:
                save_state(state_path.with_name(f"optimizer-{rank}.pt"), optimizer.state_dict())
            if rank == 0:
                save_model(state_model, config, run_path / "last")
                save_state(
                    state_path,
                    {
                        "optimizer_step": optimizer_step,
                        "optimizer": None if sharding else optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "history": history,
                        "loss_validation_best": loss_validation_best,
                        "training_time": time_previous + time.time() - time_start,
                        "finished": is_last,
                        **{key: module.state_dict() for key, module in modules.items()},
                    },
                )

        if is_last:
            if rank == 0:
                wandb.log({
                    "Informations/Stopped Early": int(stop),
                    "Informations/Steps Update": optimizer_step,
                })
            break

    wandb.finish()

    return run_path
