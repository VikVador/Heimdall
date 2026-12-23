r"""Tests for the improved MeanFlow of heimdall.model.meanflow, on Gaussian data whose flow is known exactly."""

import torch

from torch import Tensor

from heimdall.model.meanflow import loss_meanflow, sample, sample_times, velocity_meanflow

# Standard deviation of the Gaussian data, the noise having a standard deviation of 1
SIGMA = 3.0


def scale(t: Tensor) -> Tensor:
    r"""Standard deviation of the noisy data x_t = (1 - t) x_0 + t x_1 at the time t."""

    return ((1 - t) ** 2 + (SIGMA * t) ** 2).sqrt()


def exact(x: Tensor, t: Tensor, s: Tensor) -> Tensor:
    r"""Exact average velocity of the flow, x_s = x_t scale(s) / scale(t), and its limit at s = t."""

    t, s = t.view(-1, 1), s.view(-1, 1)
    rate = (SIGMA**2 * t - (1 - t)) / scale(t) ** 2
    interval = torch.where(s > t, s - t, 1.0)

    return torch.where(s > t, x * (scale(s) / scale(t) - 1) / interval, x * rate)


def test_velocity_meanflow_exact() -> None:
    r"""Determines if the exact average velocity gives back the exact velocity, for s > t and s = t."""

    x = torch.randn(64, 4, dtype=torch.float64)
    t = torch.rand(64, dtype=torch.float64) * 0.6
    s = t + torch.rand(64, dtype=torch.float64) * 0.4
    s[:16] = t[:16]

    v = velocity_meanflow(exact, x, t, s)

    assert torch.allclose(v, exact(x, t, t), atol=1e-8)


def test_velocity_meanflow_finite_difference() -> None:
    r"""Determines if a finite difference in time gives the exact velocity as the forward derivative does."""

    torch.manual_seed(0)
    x = torch.randn(64, 4, dtype=torch.float64)
    t = 0.01 + torch.rand(64, dtype=torch.float64) * 0.6
    s = t + 0.01 + torch.rand(64, dtype=torch.float64) * 0.3
    t[:8], s[8:16] = 0.0, t[8:16] + 1e-5

    v = velocity_meanflow(exact, x, t, s, step=1e-3)

    # The difference is centered inside [0, s] and one-sided at t = 0, where it is less accurate
    assert torch.allclose(v[8:], exact(x, t, t)[8:], atol=1e-4)
    assert torch.allclose(v[:8], exact(x, t, t)[:8], atol=5e-2)


def test_velocity_meanflow_gradient() -> None:
    r"""Determines if the gradients go through the average velocity only, not through its derivative."""

    weight = torch.ones(1, requires_grad=True)
    x = torch.randn(8, 4)
    t, s = torch.full((8,), 0.2), torch.full((8,), 0.7)

    v = velocity_meanflow(lambda x, t, s: weight * exact(x, t, s), x, t, s)
    (gradient,) = torch.autograd.grad(v.sum(), weight)

    assert torch.allclose(gradient, exact(x, t, s).sum())


def test_loss_meanflow_minimum() -> None:
    r"""Determines if the exact average velocity has a lower loss than wrong ones."""

    torch.manual_seed(0)
    x_1, x_0 = SIGMA * torch.randn(4096, 1), torch.randn(4096, 1)
    t, s = sample_times(4096)
    losses = [
        loss_meanflow(lambda x, t, s, f=f: f * exact(x, t, s), x_1, x_0, t, s, power=0.0)
        for f in (0.8, 1.0, 1.2)
    ]

    assert losses[1] < losses[0] and losses[1] < losses[2]


def test_sample_times() -> None:
    r"""Determines if the times are ordered in (0, 1), a part of them being equal."""

    t, s = sample_times(10_000, ratio=0.25, generator=torch.Generator().manual_seed(0))

    assert (t > 0).all() and (s < 1).all() and (s >= t).all()
    assert abs((s > t).float().mean() - 0.25) < 0.02


def test_sample_exact() -> None:
    r"""Determines if the exact average velocity turns the noise into the data, in one step or several."""

    x_0 = torch.randn(256, 4, dtype=torch.float64)

    for steps in (1, 4):
        assert torch.allclose(sample(exact, x_0, steps), SIGMA * x_0, atol=1e-8)


def test_meanflow_training() -> None:
    r"""Determines if a small network trained with the loss generates the data in one step."""

    torch.manual_seed(0)
    network = torch.nn.Sequential(
        torch.nn.Linear(2, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 1),
    )

    # The flow of Gaussian data is a scaling of x, the network learning its factor from the two times
    model = lambda x, t, s: x * network(torch.stack([t, s], dim=1))
    optimizer = torch.optim.Adam(network.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 3000)

    # The times are drawn wide, for the two ends of the flow (pure noise, data) to be trained in this small problem
    for _ in range(3000):
        x_1, x_0 = SIGMA * torch.randn(512, 1), torch.randn(512, 1)
        loss = loss_meanflow(model, x_1, x_0, *sample_times(512, mean=0.0, std=2.0), power=0.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    x = sample(model, torch.randn(8192, 1))
    print("one step", x.std(), "four steps", sample(model, torch.randn(8192, 1), 4).std())

    assert abs(x.std() - SIGMA) < 0.1 * SIGMA
