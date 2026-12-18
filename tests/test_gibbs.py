r"""Tests for the blocked Gibbs sampling of heimdall.sampling, on an Ornstein-Uhlenbeck process with exact conditionals."""

import pytest
import torch

from collections.abc import Callable
from torch import Tensor

from heimdall.sampling import block_layout, gibbs_cycle, gibbs_sampling

# Correlation of two successive states of the Ornstein-Uhlenbeck process, variance of the observation noise
ALPHA = 0.9
NOISE = 0.1


def prior_covariance(length: int) -> Tensor:
    r"""Return the covariance of a stationary Ornstein-Uhlenbeck process of unit variance (L, L)."""

    t = torch.arange(length, dtype=torch.float64)

    return ALPHA ** (t[:, None] - t[None, :]).abs()


def posterior(
    covariance: Tensor, known: Tensor, values: Tensor, noise: Tensor
) -> tuple[Tensor, Tensor]:
    r"""Return the mean and covariance of a Gaussian vector given noisy values of some of its entries.

    Arguments:
        covariance : Prior covariance, the prior mean being 0 (n, n).
        known      : Indices of the entries given (m,).
        values     : Given values, one row per sample (E, m).
        noise      : Variance of the noise of each given value (m,).

    Returns:
        mean       : Mean of every entry, one row per sample (E, n).
        covariance : Covariance of every entry (n, n).
    """

    gain = covariance[:, known] @ torch.linalg.inv(covariance[known][:, known] + torch.diag(noise))

    return values @ gain.T, covariance - gain @ covariance[known]


def exact_sampler(observed: dict[int, float], block: int, blanket: int) -> Callable:
    r"""Return a block sampler drawing each block from its exact conditional given its blanket and observations."""

    def sampler(starts: list[int], left: Tensor, right: Tensor) -> Tensor:
        drawn = []
        for n, s in enumerate(starts):
            # The window of the block and its blanket, the blanket known exactly, the observations with their noise
            window = list(range(s - blanket, s + block + blanket))
            known = list(range(blanket)) + list(range(blanket + block, 2 * blanket + block))
            inside = [
                i for i, t in enumerate(window) if t in observed and blanket <= i < blanket + block
            ]
            values = torch.cat([left[:, n], right[:, n]], dim=1)
            given = values.new_tensor([observed[window[i]] for i in inside])
            values = torch.cat([values, given.expand(len(values), -1)], dim=1)
            noise = torch.tensor([1e-12] * len(known) + [NOISE] * len(inside), dtype=torch.float64)
            mean, cov = posterior(
                prior_covariance(len(window)), torch.tensor(known + inside), values, noise
            )
            cov = cov[blanket : blanket + block, blanket : blanket + block]
            factor = torch.linalg.cholesky(cov + 1e-10 * torch.eye(block, dtype=torch.float64))
            noise_draw = torch.randn(len(values), block, dtype=torch.float64) @ factor.T
            drawn.append(mean[:, blanket : blanket + block] + noise_draw)

        return torch.stack(drawn, dim=1)

    return sampler


def test_block_layout_typical() -> None:
    r"""Determines if the blocks tile the states that can be drawn, with and without the shift."""

    assert block_layout(32, 5, 1) == [1, 6, 11, 16, 21, 26]
    assert block_layout(32, 5, 1, shift=2) == [3, 8, 13, 18, 23]


def test_block_layout_edge() -> None:
    r"""Determines if a blanket wider than the block, or a trajectory too short, is rejected."""

    with pytest.raises(AssertionError):
        block_layout(32, 1, 2)
    with pytest.raises(AssertionError):
        block_layout(6, 5, 1)
    with pytest.raises(AssertionError):
        block_layout(33, 5, 1)


def test_gibbs_cycle_keeps_ends() -> None:
    r"""Determines if a cycle leaves the known ends untouched and gives each block its own blanket."""

    x = torch.arange(11, dtype=torch.float64).reshape(1, 11)
    seen = []

    def sampler(starts: list[int], left: Tensor, right: Tensor) -> Tensor:
        seen.extend(
            (s, left[0, n, -1].item(), right[0, n, 0].item()) for n, s in enumerate(starts)
        )
        return -torch.ones(1, len(starts), 3, dtype=torch.float64)

    y = gibbs_cycle(x, sampler, block=3, blanket=1)
    assert y[0, 0] == 0 and y[0, -1] == 10 and (y[0, 1:10] == -1).all()

    # The odd blocks see the initial states, the even ones the states just drawn
    assert seen == [(1, 0.0, 4.0), (7, 6.0, 10.0), (4, -1.0, -1.0)]


def test_gibbs_sampling_typical() -> None:
    r"""Determines if the chains reach the exact posterior of an Ornstein-Uhlenbeck trajectory from a blind start."""

    torch.manual_seed(0)
    length, block, blanket, members = 22, 5, 1, 4000
    observed = {5: 1.5, 12: -1.0, 17: 0.5}
    ends = {0: 0.8, length - 1: -0.3}

    # Exact posterior of the free states, given the known ends and the noisy observations
    known = torch.tensor(list(ends) + list(observed))
    noise = torch.tensor([1e-12] * len(ends) + [NOISE] * len(observed), dtype=torch.float64)
    values = torch.tensor([list(ends.values()) + list(observed.values())], dtype=torch.float64)
    mean, cov = posterior(prior_covariance(length), known, values, noise)

    # A blind start: independent draws of the prior, the ends set to their known values
    x = torch.randn(members, length, dtype=torch.float64)
    for t, v in ends.items():
        x[:, t] = v

    x = gibbs_sampling(x, exact_sampler(observed, block, blanket), block, blanket, cycles=30)
    error = 4 * (cov.diagonal() / members).sqrt()

    assert ((x.mean(0) - mean[0]).abs() <= error + 1e-9).all()
    assert torch.allclose(x.var(0)[1:-1], cov.diagonal()[1:-1], rtol=0.1)

    # The order of the half-cycles shows in the covariance across time, which drawing every block at once would break
    lag = torch.arange(1, length - 2)
    empirical = ((x - x.mean(0))[:, lag] * (x - x.mean(0))[:, lag + 1]).mean(0)
    assert torch.allclose(empirical, cov[lag, lag + 1], atol=6 / members**0.5)
