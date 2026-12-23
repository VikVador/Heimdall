r"""Tests for heimdall.model.processor."""

import math
import pytest
import torch

from heimdall.model.processor import (
    AlignedProcessor,
    AxialRoPE,
    attention,
    date_features,
    explicit_attention,
    regrid_coordinates,
    window_days_layout,
    window_layout,
)

# Tiny common grid of 8 x 10 cells, the states filling its 6 northern rows, the SST on a coarser grid
GRID = {"shape": (8, 10), "extent": (-88.0, 90.0, -180.0, 180.0)}
ALIGNED_STATE = {"shape": (4, 3, 6, 10), "extent": (-43.5, 90.0, -180.0, 180.0)}
ALIGNED_OBSERVATIONS = {
    "sst": {"shape": (4, 5, 7), "extent": (-80.0, 80.0, -180.8, 180.8)},
    "chl": {"shape": (4, 8, 10), "extent": GRID["extent"]},
}
ALIGNED_CONFIG = {
    "block": 3,
    "hid_channels": 32,
    "hid_blocks": 2,
    "attention_heads": 2,
    "window": 2,
    "mod_features": 8,
}


def aligned_inputs(batch: int = 2) -> tuple[torch.Tensor, ...]:
    r"""Draw random noisy states of a block, its two times, its two sides, its observations and its dates.

    Arguments:
        batch : Number of samples.

    Returns:
        x_t     : Noisy states of the block (batch, 3, C, Z, Y, X).
        t       : Time of the noisy states (batch,).
        s       : Time the average velocity leads to (batch,).
        x_left  : States of the day before the block (batch, 1, C, Z, Y, X).
        x_right : States of the day after the block (batch, 1, C, Z, Y, X).
        y       : Observations and coverage of each source (batch, 3, C + 1, Y, X).
        cond    : Date features of each sample (batch, 4).
    """

    x_t = torch.randn(batch, 3, *ALIGNED_STATE["shape"])
    x_left, x_right = torch.randn(2, batch, 1, *ALIGNED_STATE["shape"])
    t = torch.rand(batch) / 2
    y = {}
    for name, grid in ALIGNED_OBSERVATIONS.items():
        channels, *shape = grid["shape"]
        y[name] = torch.cat(
            [torch.randn(batch, 3, channels, *shape), torch.rand(batch, 3, 1, *shape)], dim=2
        )

    return x_t, t, t + 0.5, x_left, x_right, y, date_features(["2012-08-01", "2015-02-14"][:batch])


def aligned_model() -> AlignedProcessor:
    r"""Build a tiny aligned processor, its last layer drawn at random (0 at the start of a training)."""

    torch.manual_seed(0)
    model = AlignedProcessor(ALIGNED_STATE, ALIGNED_OBSERVATIONS, GRID, **ALIGNED_CONFIG)
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.normal_(module.weight, std=0.1)

    return model


def test_aligned_processor_shapes() -> None:
    r"""Determines if the aligned processor gives a finite average velocity of each day of the block."""

    model = aligned_model()
    u = model(*aligned_inputs())

    assert u.shape == (2, 3, *ALIGNED_STATE["shape"]) and torch.isfinite(u).all()
    assert model.tokens == 4 * 5 and model.offset == 2


def test_aligned_processor_one_way() -> None:
    r"""Determines if the observation stream ignores the states, and if the states read everything else."""

    model = aligned_model()
    x_t, t, s, x_left, x_right, y, cond = aligned_inputs()

    outputs = []
    model.blocks_obs[-1].register_forward_hook(lambda module, args, output: outputs.append(output))

    u = model(x_t, t, s, x_left, x_right, y, cond)
    u_states = model(-x_t, t, s, x_left + 1.0, -x_right, y, cond)
    u_obs = model(x_t, t, s, x_left, x_right, {name: 2 * v for name, v in y.items()}, cond)
    u_time = model(x_t, t, s + 0.25, x_left, x_right, y, cond)

    assert torch.equal(outputs[0], outputs[1]) and not torch.equal(outputs[0], outputs[2])
    assert not torch.allclose(u, u_states) and not torch.allclose(u, u_obs)
    assert not torch.allclose(u, u_time)


def test_aligned_processor_hidden() -> None:
    r"""Determines if hidden observations (none given) are the same as zeros with a coverage of 0."""

    model = aligned_model()
    x_t, t, s, x_left, x_right, y, cond = aligned_inputs()
    zeros = {name: torch.zeros_like(v) for name, v in y.items()}

    u_hidden = model(x_t, t, s, x_left, x_right, {}, cond)
    u_zeros = model(x_t, t, s, x_left, x_right, zeros, cond)

    assert torch.allclose(u_hidden, u_zeros, atol=1e-6)


def test_aligned_processor_forward_derivative() -> None:
    r"""Determines if the forward derivative of the processor along its time matches a finite difference."""

    model = aligned_model()
    x_t, t, s, x_left, x_right, y, cond = aligned_inputs()
    network = lambda t: model(x_t, t, s, x_left, x_right, y, cond)

    with explicit_attention():
        _, derivative = torch.func.jvp(network, (t,), (torch.ones_like(t),))
    # The step is small against the period of the fastest features of the time (1000 t)
    difference = (network(t + 1e-4) - network(t - 1e-4)) / 2e-4

    assert derivative.abs().max() > 0
    assert (derivative - difference).abs().max() < 0.05 * derivative.abs().max()


def test_attention_explicit() -> None:
    r"""Determines if the explicit attention matches the fused one, with a mask and queries in several parts."""

    q, k, v = torch.randn(2, 4, 5000, 8), torch.randn(2, 4, 7, 8), torch.randn(2, 4, 7, 8)
    mask = torch.rand(2, 1, 1, 7) > 0.3
    mask[..., 0] = True

    fused = attention(q, k, v, mask)
    with explicit_attention():
        explicit = attention(q, k, v, mask)

    assert torch.allclose(fused, explicit, atol=1e-5)


def test_first_guess_linear() -> None:
    r"""Determines if the first guess goes linearly from the day before the block to the day after."""

    model = aligned_model()
    x_left = torch.zeros(1, 1, *ALIGNED_STATE["shape"])
    x_right = torch.full((1, 1, *ALIGNED_STATE["shape"]), 4.0)

    guess = model.first_guess(x_left, x_right)

    assert guess.shape == (1, 3, *ALIGNED_STATE["shape"])
    assert torch.allclose(guess[0, :, 0, 0, 0, 0], torch.tensor([1.0, 2.0, 3.0]))


def test_aligned_processor_misaligned() -> None:
    r"""Determines if states whose rows are not rows of the common grid are refused."""

    state = {**ALIGNED_STATE, "extent": (-40.0, 90.0, -180.0, 180.0)}

    with pytest.raises(AssertionError, match="rows of the grid"):
        AlignedProcessor(state, ALIGNED_OBSERVATIONS, GRID, **ALIGNED_CONFIG)


def test_rope_periodic_longitude() -> None:
    r"""Determines if the rotary embedding gives the same rotations to tokens 360° apart in longitude."""

    rope = AxialRoPE(channels=64, attention_heads=2)
    pos = torch.randn(16, 4)
    shifted = pos + torch.tensor([0.0, 2 * math.pi, 0.0, 0.0])

    theta, theta_shifted = rope(pos), rope(shifted)

    assert torch.allclose(theta.cos(), theta_shifted.cos(), atol=1e-4)
    assert torch.allclose(theta.sin(), theta_shifted.sin(), atol=1e-4)

    # The latitude, not periodic, does change the rotations
    shifted = pos + torch.tensor([2 * math.pi, 0.0, 0.0, 0.0])
    assert not torch.allclose(rope(pos).cos(), rope(shifted).cos(), atol=1e-2)


def test_window_layout_typical() -> None:
    r"""Determines if the windows cut each day of a grid into squares holding every token once."""

    groups = window_layout(days=2, lat=4, lon=6, window=2, shifted=False)

    assert groups.shape == (12, 4)
    assert torch.equal(groups.flatten().sort().values, torch.arange(48))
    assert groups[0].tolist() == [0, 1, 6, 7]


def test_window_layout_shifted_wraps() -> None:
    r"""Determines if the shifted windows join the two edges of the longitude and pad the latitude."""

    groups = window_layout(days=1, lat=4, lon=6, window=2, shifted=True)
    real = groups[groups >= 0]

    assert torch.equal(real.sort().values, torch.arange(24))
    assert any({0, 5} <= set(g.tolist()) for g in groups)
    assert (groups == -1).any()


def test_window_days_layout_typical() -> None:
    r"""Determines if each token is in exactly one window, a window holding the same cells on every day."""

    for shifted in (False, True):
        groups = window_days_layout(3, 5, 6, 4, shifted)
        real = groups[groups >= 0]
        days = groups.view(len(groups), 3, 16)

        assert torch.equal(real.sort().values, torch.arange(3 * 5 * 6))
        assert ((days[:, 1] - days[:, 0])[days[:, 0] >= 0] == 30).all()


def test_regrid_coordinates_typical() -> None:
    r"""Determines if a field keeps its values on its own grid, and a linear field on a finer grid inside."""

    field = torch.arange(20.0).view(1, 1, 4, 5)
    extent = (-80.0, 80.0, -180.0, 180.0)

    same = regrid_coordinates(extent, extent, (4, 5))
    regrid = torch.nn.functional.grid_sample(field, same[None], align_corners=False)

    # A grid twice finer: its cells inside the coarse cell centers are the mean of their neighbors
    finer = regrid_coordinates(extent, extent, (8, 10))
    upsampled = torch.nn.functional.grid_sample(field, finer[None], align_corners=False)

    assert torch.allclose(regrid, field, atol=1e-5)
    assert torch.allclose(upsampled[0, 0, 1, 1], torch.tensor(0.0 + 0.25 + 5 * 0.25))


def test_regrid_coordinates_outside() -> None:
    r"""Determines if the cells of a target grid beyond the source grid read 0."""

    field = torch.ones(1, 1, 4, 5)
    coords = regrid_coordinates((-40.0, 40.0, -180.0, 180.0), (-80.0, 80.0, -180.0, 180.0), (8, 5))
    regrid = torch.nn.functional.grid_sample(field, coords[None], align_corners=False)

    assert (regrid[0, 0, :2] == 0).all() and (regrid[0, 0, -2:] == 0).all()
    assert (regrid[0, 0, 3:5] == 1).all()


def test_date_features_typical() -> None:
    r"""Determines if a day of the year has the same features every year, the first and last days being close."""

    features = date_features(["2012-01-01", "2015-01-01", "2013-12-31", "2014-07-02"])

    assert features.shape == (4, 4)
    assert torch.allclose(features[0], features[1]) and torch.allclose(
        features[0], features[2], atol=0.05
    )
    assert torch.allclose(features[3], torch.tensor([0.0, 0.0, -1.0, 1.0]), atol=0.03)
