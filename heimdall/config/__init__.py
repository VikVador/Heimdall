r"""Global paths."""

__all__ = [
    "PATH_SCRATCH",
    "PATH_PROJECT",
    "PATH_MODELS",
    "PATH_LATENTS",
    "PATH_ANALYSIS",
    "DATA_SOURCE",
    "OSN_STORAGE",
    "PATH_OSN",
    "PATH_GLORYS_DAYS",
    "GLORYS_DAYS_COARSENING",
    "PATH_DATASETS",
    "PATH_MASKS",
    "PATH_STATS",
    "PATH_EXCLUDED_DAYS",
    "PATH_ARTEFACTS",
]

import os

from pathlib import Path

# fmt: off
#
# ----- Main Folders
#
PATH_SCRATCH = Path(os.environ.get("SCRATCH", "/scratch/vm3158"))
PATH_PROJECT = PATH_SCRATCH / "heimdall"

# ----- Subfolders
#
PATH_MODELS   = PATH_PROJECT / "models"

# Latents of a dataset, in the folder named after the run and the checkpoint of the autoencoder that encoded them
PATH_LATENTS  = PATH_PROJECT / "latents"
PATH_ANALYSIS = Path(__file__).parents[2] / "experiments" / "analysis"

# ----- Datasets
#
# Where the datasets are read: "osn" (the public bucket, from anywhere) or "torch" (its copy on the scratch of Torch,
# much faster to read); the copy has the same folders and files as the bucket
DATA_SOURCE = "torch"

# Anonymous connection to the public bucket
OSN_STORAGE = {"anon": True, "client_kwargs": {"endpoint_url": "https://nyu1.osn.mghpcc.org"}}

# Creating paths to the datasets, on the OSN storage or on Torch
PATH_BUCKET = "s3://m2lines-pubs/Datasets"
PATH_OSN    = PATH_BUCKET if DATA_SOURCE == "osn" else str(PATH_PROJECT / "datasets" / "osn")

# The store of GLORYS (12 TB) stays on OSN: on Torch, its days already preprocessed with a coarsening of 4 are read
# instead, the other days and coarsenings coming from OSN
PATH_GLORYS_DAYS       = None if DATA_SOURCE == "osn" else PATH_PROJECT / "datasets" / "glorys-c4"
GLORYS_DAYS_COARSENING = 4

GLORYS      = f"{PATH_OSN}/Glorys"
# The satellites are read from OSN once their copy on Torch is removed
PATH_SATELLITES = f"{PATH_OSN}/Satellites"
if DATA_SOURCE == "torch" and not Path(PATH_SATELLITES).exists():
    PATH_SATELLITES = f"{PATH_BUCKET}/Satellites"

TEMPERATURE = f"{PATH_SATELLITES}/Temperature"
SALINITY    = f"{PATH_SATELLITES}/Salinity"
WIND        = f"{PATH_SATELLITES}/Wind"
CHLOROPHYLL = f"{PATH_SATELLITES}/Chlorophyll"

FOLDERS = {
    "glorys"   : GLORYS,
    "sst"      : TEMPERATURE,
    "sss_asc"  : SALINITY,
    "sss_des"  : SALINITY,
    "wind_asc" : WIND,
    "wind_des" : WIND,
    "chl"      : CHLOROPHYLL,
}

# The fake observations are made from the surface of GLORYS: its mask, statistics and artefact columns are theirs
FAKE_STYLES    = ["l4", "l3"]
FAKE_VARIABLES = ["thetao", "so", "uo", "vo"]
FAKE           = f"{PATH_OSN}/Fake"
FOLDERS       |= {f"fake_{style}_{variable}": GLORYS for style in FAKE_STYLES for variable in FAKE_VARIABLES}

# Creating path to data files
PATH_MASKS          = {modality: f"{folder}/mask.zarr" for modality, folder in FOLDERS.items()}
PATH_STATS          = {
    modality: f"{folder}/statistics-{'glorys' if folder == GLORYS else modality}.json" for modality, folder in FOLDERS.items()
}
PATH_EXCLUDED_DAYS  = {modality: f"{folder}/excluded-days-{modality}.json" for modality, folder in FOLDERS.items()}

# Columns of GLORYS with values out of their physical bounds on many days (fixed artefacts of the model), the
# observations keeping their gaps (their contaminations by ice or RFI are transient)
PATH_ARTEFACTS = {modality: f"{GLORYS}/artefacts-glorys.npy" for modality, folder in FOLDERS.items() if folder == GLORYS}

PATH_DATASETS = {
    "glorys"   : f"{PATH_BUCKET}/Glorys/cmems_glorys_2000-2025_daily_4320x2041x50.zarr",
    "sst"      : f"{TEMPERATURE}/cmems_temperature_2000-2025_daily_3600x1600.zarr",
    "sss_asc"  : f"{SALINITY}/cmems_salinity-asc_2010-2025_daily_1800x837.zarr",
    "sss_des"  : f"{SALINITY}/cmems_salinity-des_2010-2025_daily_1800x837.zarr",
    "wind_asc" : f"{WIND}/cmems_wind-asc_2000-2025_daily_1440x720.zarr",
    "wind_des" : f"{WIND}/cmems_wind-des_2000-2025_daily_1440x720.zarr",
    "chl"      : f"{CHLOROPHYLL}/cmems_chlorophyll_2000-2025_daily_8640x4320.zarr",
}

# One store per style of fake observations, holding the four surface variables on the grid of GLORYS
PATH_DATASETS |= {
    f"fake_{style}_{variable}": f"{FAKE}/glorys_fake-{style}_2000-2025_daily_4320x2041.zarr"
    for style in FAKE_STYLES
    for variable in FAKE_VARIABLES
}
