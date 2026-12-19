r"""Encode every day of a modality into its latent space with its trained autoencoder, and the statistics of the latents."""

import argparse
import dask.array
import hashlib
import numpy as np
import shutil
import torch
import xarray as xr
import zarr

from omegaconf import OmegaConf
from pathlib import Path
from shaggy.tools import load_config, load_weights
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from heimdall.config import PATH_LATENTS, PATH_MODELS
from heimdall.data import DATASET_DATES_TEST, DATASET_DATES_TRAINING, DATASET_DATES_VALIDATION
from heimdall.data.dataset import HeimdallDataset, get_excluded_days
from heimdall.data.tools import moments
from heimdall.model.autoencoders import AutoEncoder
from heimdall.model.encoders import Encoder

# fmt: off
#
# ----- Splits of the datasets
#
SPLITS = {
    "training"   : DATASET_DATES_TRAINING,
    "validation" : DATASET_DATES_VALIDATION,
    "test"       : DATASET_DATES_TEST,
}


def create_store(
    path  : Path,
    dates : list[str],
    shape : tuple[int, ...],
    dims  : list[str],
    attrs : dict[str, str],
) -> None:
    r"""Create the latent store of a split, no day being encoded yet, or check that an existing one can be resumed.

    Arguments:
        path  : Path of the latent zarr store.
        dates : Date strings 'YYYY-MM-DD' of the days of the split.
        shape : Shape of the latents of a day (C_z, [Z',] Y', X').
        dims  : Names of the dimensions of the latents, starting with 'time'.
        attrs : Modality, model and fingerprint of the weights of the encoder.
    """

    time = np.array(dates, dtype="datetime64[ns]")

    # A store is only resumed with the same encoder and the same days, the latents of two encoders never being mixed
    if path.exists():
        store = xr.open_zarr(path, chunks=None)
        valid = store.attrs == attrs and np.array_equal(store.time.values, time)
        assert valid, f"ERROR - {path} holds the latents of {store.attrs} on other days or with other weights, delete it to encode again."
        return

    # Only the metadata, the dates and the flags are written, the days not encoded yet reading as NaN
    latents = dask.array.full((len(dates), *shape), np.nan, dtype=np.float16, chunks=(1, *shape))
    variables = {
        "latents" : (dims, latents),
        "encoded" : ("time", np.zeros(len(dates), dtype=bool)),
    }
    encoding = {"latents": {"chunks": (1, *shape), "fill_value": np.nan}}

    # The observations also store the fraction of each latent cell observed that day
    if len(shape) == 3:
        variables["coverage"] = (["time", "y", "x"], dask.array.full((len(dates), *shape[1:]), np.nan, dtype=np.float16, chunks=(1, *shape[1:])))
        encoding["coverage"] = {"chunks": (1, *shape[1:]), "fill_value": np.nan}

    # Written then renamed, the tasks of a job array creating it at the same time
    temporary = path.with_name(f"{path.name}.{np.random.randint(1 << 30)}")
    xr.Dataset(variables, coords={"time": time}, attrs=attrs).to_zarr(
        temporary,
        mode     = "w",
        compute  = False,
        encoding = encoding,
    )
    try:
        temporary.rename(path)
    except OSError:
        shutil.rmtree(temporary)


def encode(
    model           : Encoder,
    dataset         : HeimdallDataset,
    path            : Path,
    batch_size      : int,
    num_workers     : int,
    prefetch_factor : int,
    task            : int = 0,
    tasks           : int = 1,
) -> None:
    r"""Encode the days of a split not encoded yet, in order, writing their latents one batch at a time.

    Arguments:
        model           : Encoder of the modality, in evaluation mode.
        dataset         : Days of the split, one per sample.
        path            : Path of the latent zarr store, created by create_store.
        batch_size      : Number of days encoded at once.
        num_workers     : Number of worker processes loading the days.
        prefetch_factor : Number of batches prefetched per worker.
        task            : Index of the task among the parallel ones, each encoding its own days.
        tasks           : Number of parallel tasks.
    """

    device = next(model.parameters()).device
    store  = zarr.open_group(path, mode="r+")

    # The flags are stored as integers by xarray, 1 for a day already encoded
    remaining = np.flatnonzero(store["encoded"][:] == 0)
    remaining = remaining[remaining % tasks == task]
    if len(remaining) == 0:
        return

    # Workers are spawned, since the connections to OSN (s3fs) hang in forked processes
    dataloader = DataLoader(
        Subset(dataset, remaining.tolist()),
        batch_size              = batch_size,
        shuffle                 = False,
        drop_last               = False,
        num_workers             = num_workers,
        prefetch_factor         = prefetch_factor if num_workers > 0 else None,
        pin_memory              = True,
        multiprocessing_context = "spawn" if num_workers > 0 else None,
    )

    batches = tqdm(dataloader, desc=f"{dataset.modality} {path.stem}", mininterval=60)

    for start, (x, mask, dates) in zip(range(0, len(remaining), batch_size), batches, strict=True):
        days = remaining[start : start + len(x)]

        # Security
        assert list(dates[0]) == [dataset.dates[i] for i in days], f"ERROR - The batch of {dates[0][0]} is not in the order of the store."

        # The network runs in bfloat16 as in its training, float16 holding its outputs exactly (up to 65,504)
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            z = model(x[:, 0].to(device, non_blocking=True)).half().cpu().numpy()

        # Security
        assert np.isfinite(z).all(), f"ERROR - Latents out of the range of float16 (or NaN) from {dates[0][0]}."

        # The days are flagged once their latents are written, a stopped job encoding the others when resumed
        store["latents"].oindex[days] = z
        if "coverage" in store:
            store["coverage"].oindex[days] = coverage(mask[:, 0], z.shape[-2:])
        store["encoded"].oindex[days] = True


def coverage(mask: torch.Tensor, shape: tuple[int, int]) -> np.ndarray:
    r"""Compute the fraction of the points of each latent cell observed on a day, land counting as not observed.

    Arguments:
        mask  : Points with a value of an observation product (B, C, Y, X), the variables sharing their swaths.
        shape : Shape of its latent grid (Y', X'), dividing (Y, X) exactly.

    Returns:
        coverage : Fraction of each latent cell observed (B, Y', X'), in [0, 1].
    """

    # Security
    assert mask.shape[-2] % shape[0] == 0 and mask.shape[-1] % shape[1] == 0, f"ERROR - The latent grid {shape} does not divide {tuple(mask.shape[-2:])}."

    kernel = (mask.shape[-2] // shape[0], mask.shape[-1] // shape[1])

    return torch.nn.functional.avg_pool2d(mask[:, :1].float(), kernel)[:, 0].half().numpy()


def compute_statistics(latents: xr.DataArray, days: int = 32) -> np.ndarray:
    r"""Compute the mean and standard deviation of each latent channel, over every day and every point.

    Arguments:
        latents : Latents (T, C_z, [Z',] Y', X'), read a few days at a time.
        days    : Number of days read at once.

    Returns:
        statistics : Mean and standard deviation of each channel (2, C_z).
    """

    sums = 0.0
    for start in range(0, len(latents), days):
        z     = torch.from_numpy(latents[start : start + days].values)
        sums += moments(z).transpose(1, 2).flatten(2).sum(dim=-1)

    count, total, squares = sums.numpy()
    mean = total / count

    # A channel left unused by the encoder is constant, its tiny std keeping the standardization finite
    std = np.sqrt(np.maximum(squares / count - mean**2, 1e-16))

    return np.stack([mean, std]).astype(np.float32)


def save_statistics(path: Path) -> None:
    r"""Save the mean and standard deviation of each latent channel over the training split, once fully encoded.

    Arguments:
        path : Folder of the latents of the encoder, holding the store of the training split.
    """

    store = xr.open_zarr(path / "training.zarr", chunks=None)

    # The statistics wait for the last task of a job array
    if not store.encoded.all():
        print(f"Days of {path / 'training.zarr'} are not encoded yet, run again for the statistics.")
        return

    xr.Dataset(
        {"latents": (["statistic", "channel"], compute_statistics(store.latents))},
        coords = {"statistic": ["mean", "std"]},
        attrs  = store.attrs,
    ).to_zarr(path / "statistics.zarr", mode="w")


def encode_modality(
    run             : str,
    checkpoint      : str,
    splits          : list[str],
    batch_size      : int,
    num_workers     : int,
    prefetch_factor : int = 2,
    task            : int = 0,
    tasks           : int = 1,
) -> None:
    r"""Encode the splits of the modality of a trained autoencoder, and save the statistics of the training latents.

    Arguments:
        run             : Folder of the trained autoencoder in PATH_MODELS.
        checkpoint      : Checkpoint of the run, 'best-validation', 'best-training' or 'last'.
        splits          : Splits to encode, among 'training', 'validation' and 'test'.
        batch_size      : Number of days encoded at once.
        num_workers     : Number of worker processes loading the days.
        prefetch_factor : Number of batches prefetched per worker.
        task            : Index of the task among the parallel ones, each encoding its own days.
        tasks           : Number of parallel tasks.
    """

    # Security
    for split in splits:
        assert split in SPLITS, f"ERROR - split must be one of {list(SPLITS)}, got {split}."
    assert 0 <= task < tasks, f"ERROR - task must be in [0, {tasks}), got {task}."

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path     = PATH_MODELS / run / checkpoint
    config   = OmegaConf.to_container(load_config(path))
    model    = load_weights(AutoEncoder(**config), path, device=str(device)).encoder.eval()
    modality = model.modality

    # The fingerprint of the weights tells a resumed encoding that the checkpoint was not replaced meanwhile
    attrs = {
        "modality" : modality,
        "model"    : f"{run}/{checkpoint}",
        "weights"  : hashlib.sha256((path / "model.pth").read_bytes()).hexdigest()[:16],
    }
    shape = (model.lat_channels, *model.shape)
    dims  = ["time", "channel", "level", "y", "x"] if len(model.shape) == 3 else ["time", "channel", "y", "x"]

    # The latents are written next to the run and checkpoint of their autoencoder, e.g. PATH_LATENTS/AE_glorys_.../best-validation
    path_latents = PATH_LATENTS / run / checkpoint
    path_latents.mkdir(parents=True, exist_ok=True)

    for split in splits:
        dataset = HeimdallDataset(*SPLITS[split], modality, coarsening=model.coarsening, excluded_days=get_excluded_days(modality))
        create_store(path_latents / f"{split}.zarr", dataset.dates, shape, dims, attrs)
        encode(model, dataset, path_latents / f"{split}.zarr", batch_size, num_workers, prefetch_factor, task, tasks)

    # Only the training split defines the statistics used to standardize the latents
    if "training" in splits:
        save_statistics(path_latents)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Encode every day of the splits of the modality of a trained autoencoder.")
    parser.add_argument("--run",         type=str, required=True,             help="Folder of the trained autoencoder in PATH_MODELS.")
    parser.add_argument("--checkpoint",  type=str, default="best-validation", help="Checkpoint of the run.")
    parser.add_argument("--splits",      type=str, nargs="+", default=list(SPLITS), help="Splits to encode.")
    parser.add_argument("--batch-size",  type=int, default=4,                 help="Number of days encoded at once.")
    parser.add_argument("--num-workers", type=int, default=6,                 help="Number of worker processes loading the days.")
    parser.add_argument("--task",        type=int, default=0,                 help="Index of the task among the parallel ones.")
    parser.add_argument("--tasks",       type=int, default=1,                 help="Number of parallel tasks, each encoding its own days.")

    # Launched by cluster/jobs/task.sbatch on one GPU, a job array encoding in parallel
    args = parser.parse_args()
    encode_modality(args.run, args.checkpoint, args.splits, args.batch_size, args.num_workers, task=args.task, tasks=args.tasks)
