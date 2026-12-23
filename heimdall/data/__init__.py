r"""Information about our datasets, the GLORYS states and the surface observations."""

__all__ = [
    "VARIABLES_BOUNDS",
    "VARIABLES_LOG10",
    "DATASET_DATES_TRAINING",
    "DATASET_DATES_VALIDATION",
    "DATASET_DATES_TEST",
    "DATASET_VARIABLES",
    "DATASET_REGION",
    "DATASET_PADDING",
    "DATASET_SHAPES",
    "DATASET_EXTENT",
    "FAKE_MASKS",
    "FAKE_NOISE",
    "FAKE_OBSERVATIONS",
    "MODALITIES",
    "OBSERVATIONS",
]

from heimdall.config import FAKE_STYLES, FAKE_VARIABLES

# fmt: off
#
# ----- Preprocessing
#
# Physical bounds of each variable, in the units of its store (SST in kelvin), a value outside being an error
VARIABLES_BOUNDS = {
    "thetao"                  : (-2.5,   40.0),
    "so"                      : (0.0,    45.0),
    "uo"                      : (-4.0,   4.0),
    "vo"                      : (-4.0,   4.0),
    "sea_surface_temperature" : (271.0,  313.15),
    "Sea_Surface_Salinity"    : (2.0,    42.0),
    "eastward_wind"           : (-40.0,  40.0),
    "northward_wind"          : (-40.0,  40.0),
    "CHL"                     : (0.01,   100.0),
}

# Variables spanning several orders of magnitude, used in log10 (statistics included)
VARIABLES_LOG10 = ["CHL"]

# ----- Splits
#
DATASET_DATES_TRAINING   = ("2000-01-01", "2021-12-31")
DATASET_DATES_VALIDATION = ("2022-01-01", "2023-12-31")
DATASET_DATES_TEST       = ("2024-01-01", "2025-12-31")

# ----- Variables
#
DATASET_VARIABLES = {
    "glorys"   : ["thetao", "so", "uo", "vo"],
    "sst"      : ["sea_surface_temperature"],
    "sss_asc"  : ["Sea_Surface_Salinity"],
    "sss_des"  : ["Sea_Surface_Salinity"],
    "wind_asc" : ["eastward_wind", "northward_wind"],
    "wind_des" : ["eastward_wind", "northward_wind"],
    "chl"      : ["CHL"],
}

# Surface observation products, given to the processor with the GLORYS states
OBSERVATIONS = [modality for modality in DATASET_VARIABLES if modality != "glorys"]

# ----- Fake observations
#
# Surface of GLORYS at full resolution with the error of a satellite product: complete (L4), or with the gaps of
# the real L3 product of the same day (L3), one modality per style and variable, e.g. fake_l4_thetao
FAKE_OBSERVATIONS = {
    f"fake_{style}_{variable}": (style, variable) for style in FAKE_STYLES for variable in FAKE_VARIABLES
}

# Mean and standard deviation of the error (observation - truth) of the CMEMS products, from their quality
# documents (QUID): SST L3S 010_039 and OSTIA 010_011, SSS SMOS 015_014 (robust) and 015_013, currents 015_003
# (no L3 product of the currents exists, they take the error of the L4)
FAKE_NOISE = {
    "l4" : {"thetao": (-0.03, 0.42), "so": (0.00,  0.27), "uo": (0.0, 0.16), "vo": (0.0, 0.16)},
    "l3" : {"thetao": (-0.16, 0.51), "so": (-0.04, 0.90), "uo": (0.0, 0.16), "vo": (0.0, 0.16)},
}

# Real L3 products whose gaps of the day are given to each fake L3 variable, their passes being merged; the
# currents take the swaths of the scatterometers (the geometry of a future Doppler scatterometer)
FAKE_MASKS = {
    "thetao" : ["sst"],
    "so"     : ["sss_asc", "sss_des"],
    "uo"     : ["wind_asc", "wind_des"],
    "vo"     : ["wind_asc", "wind_des"],
}

DATASET_VARIABLES |= {modality: [variable] for modality, (_, variable) in FAKE_OBSERVATIONS.items()}

MODALITIES = list(DATASET_VARIABLES)

# ----- Domain
#
DATASET_REGION = {
    "glorys"   : {"x": slice(0, 4320), "y": slice(25, 2041), "z": slice(0, 48)},
    "sst"      : {"x": slice(0, 3600), "y": slice(0,  1600)},
    "sss_asc"  : {"x": slice(0, 1800), "y": slice(5,   837)},
    "sss_des"  : {"x": slice(0, 1800), "y": slice(5,   837)},
    "wind_asc" : {"x": slice(0, 1440), "y": slice(46,  718)},
    "wind_des" : {"x": slice(0, 1440), "y": slice(46,  718)},
    "chl"      : {"x": slice(0, 8640), "y": slice(32, 4320)},
} | {modality: {"x": slice(0, 4320), "y": slice(25, 2041)} for modality in FAKE_OBSERVATIONS}

# Longitudes added on each side of the region, taken from the other side of the globe (periodic)
DATASET_PADDING = {
    "glorys"   : 0,
    "sst"      : 8,
    "sss_asc"  : 4,
    "sss_des"  : 4,
    "wind_asc" : 0,
    "wind_des" : 0,
    "chl"      : 0,
} | dict.fromkeys(FAKE_OBSERVATIONS, 0)

DATASET_SHAPES = {
    modality: tuple(
        region[axis].stop - region[axis].start + (2 * DATASET_PADDING[modality] if axis == "x" else 0)
        for axis in ("z", "y", "x")
        if axis in region
    )
    for modality, region in DATASET_REGION.items()
}

# Southern, northern, western and eastern edges of each cropped grid [°], padding included (from the coordinates
# of the masks), the longitudes of the padding continuing beyond ±180°
DATASET_EXTENT = {
    "glorys"   : (-77.9583, 90.0417, -180.0417, 179.9583),
    "sst"      : (-80.0000, 80.0000, -180.8000, 180.8000),
    "sss_asc"  : (-82.7000, 83.7000, -180.9000, 180.7000),
    "sss_des"  : (-82.7000, 83.7000, -180.9000, 180.7000),
    "wind_asc" : (-78.5000, 89.5000, -180.0000, 180.0000),
    "wind_des" : (-78.5000, 89.5000, -180.0000, 180.0000),
    "chl"      : (-88.6667, 90.0000, -180.0000, 180.0000),
}
DATASET_EXTENT |= dict.fromkeys(FAKE_OBSERVATIONS, DATASET_EXTENT["glorys"])
