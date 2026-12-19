r"""Improved MeanFlow: a network trained to give the average velocity of a flow between two times, for a
generation in one or a few evaluations.

The flow follows the conventions of the flow_matching library: x_t = (1 - t) x_0 + t x_1 goes from the noise x_0
(t = 0) to the data x_1 (t = 1), with the velocity x_1 - x_0. The network u(x_t, t, s) is the average velocity from
t to a later time s, so that x_s = x_t + (s - t) u(x_t, t, s), and v(x_t, t) = u(x_t, t, t) is the velocity at t.

References:
    | Improved Mean Flows: On the Challenges of Fastforward Generative Models (Geng et al., 2025)
    | https://arxiv.org/abs/2512.02012

    | Mean Flows for One-step Generative Modeling (Geng et al., 2025)
    | https://arxiv.org/abs/2505.13447
"""

__all__ = [
    "loss_meanflow",
    "sample",
    "sample_times",
    "velocity_meanflow",
]

import torch

from collections.abc import Callable
from flow_matching.path import CondOTProbPath
from torch import Tensor

# A network of average velocities takes the noisy data and the two times, (B, ...), (B,) and (B,)
Velocity = Callable[[Tensor, Tensor, Tensor], Tensor]


def sample_times(
    batch: int,
    ratio: float = 0.5,
    mean: float = 0.4,
    std: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Draw the two times of each sample from a logit-normal distribution, a part of the samples having s = t.

    Arguments:
        batch     : Number of samples B.
        ratio     : Fraction of the samples with s > t, the others training the velocity itself (s = t).
        mean      : Mean of the normal variable (the paper uses -0.4 with a time going from data to noise).
        std       : Standard deviation of the normal variable.
        generator : Random generator.

    Returns:
        t : Time of the noisy data (B,), in (0, 1).
        s : Time the average velocity leads to (B,), with s >= t.
    """

    times = torch.sigmoid(mean + std * torch.randn(batch, 2, generator=generator))
    t, s = times.amin(dim=1), times.amax(dim=1)
    same = torch.rand(batch, generator=generator) >= ratio

    return t, torch.where(same, t, s)


def velocity_meanflow(
    network: Velocity,
    x_t: Tensor,
    t: Tensor,
    s: Tensor,
    network_jvp: Velocity | None = None,
    step: float | None = None,
) -> Tensor:
    r"""Rebuild the velocity at the time t from a network of average velocities, the gradients going through u only.

    The identity v = u - (s - t) du/dt (the total derivative following the flow) gives the velocity from the
    average velocity u. The derivative is a forward derivative (JVP) of the network along (v, 1, 0), v being its
    own prediction u(x_t, t, t), and takes no gradient: it runs in a pass without gradients, the gradients coming
    from an usual pass (compatible with gradient checkpointing and distributed training).

    Arguments:
        network     : Network of average velocities u(x_t, t, s).
        x_t         : Noisy data (B, ...).
        t           : Time of the noisy data (B,).
        s           : Time the average velocity leads to, s >= t (B,).
        network_jvp : Network of the passes without gradients (e.g. without its distributed wrapper), or None.
        step        : Time step of a centered finite difference replacing the forward derivative (two usual passes,
                      to run in float32), None for the forward derivative.

    Returns:
        v : Velocity at the time t (B, ...).
    """

    network_jvp = network if network_jvp is None else network_jvp
    interval = (s - t).view(-1, *[1] * (x_t.dim() - 1))

    # The samples with s = t need no derivative, their loss being the one of flow matching
    dudt = torch.zeros_like(x_t)
    if (s > t).any():
        with torch.no_grad():
            v = network_jvp(x_t, t, t).to(x_t.dtype)
            if step is None:
                tangents = (v, torch.ones_like(t), torch.zeros_like(s))
                dudt = torch.func.jvp(network_jvp, (x_t, t, s), tangents)[1].to(x_t.dtype)
            else:
                # The two times stay in [0, s], where the network is trained: a short interval gets a short step
                before, after = (t - step).clamp(min=0), torch.minimum(t + step, s)
                shape = (-1, *[1] * (x_t.dim() - 1))
                ahead = network_jvp(x_t + (after - t).view(shape) * v, after, s)
                behind = network_jvp(x_t + (before - t).view(shape) * v, before, s)
                dudt = (ahead - behind).to(x_t.dtype) / (after - before).clamp(min=1e-6).view(
                    shape
                )

    return network(x_t, t, s) - interval * dudt


def loss_meanflow(
    network: Velocity,
    x_1: Tensor,
    x_0: Tensor,
    t: Tensor,
    s: Tensor,
    power: float = 1.0,
    epsilon: float = 1e-3,
    network_jvp: Velocity | None = None,
    step: float | None = None,
) -> Tensor:
    r"""Compute the loss of the improved MeanFlow: the velocity rebuilt from the network against the true one.

    Arguments:
        network     : Network of average velocities u(x_t, t, s).
        x_1         : Data (B, ...).
        x_0         : Noise (B, ...).
        t           : Time of the noisy data (B,).
        s           : Time the average velocity leads to, s >= t (B,).
        power       : Power p of the adaptive weight 1 / (error + epsilon)^p of each sample, 0 for none.
        epsilon     : Constant of the adaptive weight.
        network_jvp : Network of the passes without gradients (e.g. without its distributed wrapper), or None.
        step        : Time step of a centered finite difference replacing the forward derivative, None to keep it.

    Returns:
        loss : Weighted mean squared error of the velocity, averaged over the samples.
    """

    path = CondOTProbPath().sample(x_0=x_0, x_1=x_1, t=t)
    error = velocity_meanflow(network, path.x_t, t, s, network_jvp, step) - path.dx_t
    error = error.square().flatten(1).mean(dim=1)

    # Each sample weighs as the inverse of its error (without gradient), as in MeanFlow
    weight = (error.detach() + epsilon) ** -power

    return (weight * error).mean()


@torch.no_grad()
def sample(network: Velocity, x_0: Tensor, steps: int = 1) -> Tensor:
    r"""Generate data from noise, following the average velocities over a few intervals.

    Arguments:
        network : Network of average velocities u(x_t, t, s).
        x_0     : Noise (B, ...).
        steps   : Number of evaluations of the network, 1 going from noise to data at once.

    Returns:
        x_1 : Generated data (B, ...).
    """

    # Security
    assert steps >= 1, f"ERROR - steps must be at least 1, got {steps}."

    x = x_0
    times = torch.linspace(0, 1, steps + 1, device=x.device)
    for t, s in zip(times[:-1], times[1:], strict=True):
        t, s = t.expand(len(x)), s.expand(len(x))
        x = x + (s - t).view(-1, *[1] * (x.dim() - 1)) * network(x, t, s).to(x.dtype)

    return x
