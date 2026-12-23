r"""Blocked Gibbs sampling of a long trajectory with a local model of a block of states given its blanket.

The trajectory is split into blocks of B states. Each block is drawn again from its conditional given the C states
on each side (its blanket) and its observations. Blocks of the same parity do not touch each other's blanket when
B >= C, so they are all drawn at once: the odd blocks, then the even ones, form a cycle. The layout of the blocks is
shifted by B // 2 states every other cycle, so that two states split by a boundary in one cycle are drawn together in
the next. The first and last C states are never drawn: they are the known ends of the trajectory.
"""

import torch

from collections.abc import Callable
from torch import Tensor

# A sampler of blocks takes the first index of each block, the C states before and after each block,
# (E, N, C, ...) both, and returns a draw of each block (E, N, B, ...)
BlockSampler = Callable[[list[int], Tensor, Tensor], Tensor]


def block_layout(length: int, block: int, blanket: int, shift: int = 0) -> list[int]:
    r"""List the first index of every block of a trajectory, each block having its full blanket inside the trajectory.

    Arguments:
        length  : Number of states L of the trajectory, its known ends included.
        block   : Number of states B of a block.
        blanket : Number of known states C on each side of a block.
        shift   : Offset of the first block from the first state that can be drawn.

    Returns:
        starts : First index of each block, in increasing order.
    """

    # Security
    assert block >= blanket >= 1, f"ERROR - Need block >= blanket >= 1, got {block} and {blanket}."
    assert 0 <= shift < block, f"ERROR - shift must be in [0, {block}), got {shift}."
    assert length >= 2 * blanket + block, (
        f"ERROR - A trajectory of {length} states holds no block of {block}."
    )

    # Otherwise the last free states would never be drawn, in neither layout
    assert (length - 2 * blanket) % block == 0, (
        f"ERROR - The {length - 2 * blanket} free states must split into blocks of {block}."
    )

    return list(range(blanket + shift, length - blanket - block + 1, block))


def gibbs_cycle(
    x: Tensor, sampler: BlockSampler, block: int, blanket: int, shift: int = 0
) -> Tensor:
    r"""Draw every block of a trajectory once, the odd blocks at once, then the even ones.

    Arguments:
        x       : Trajectories, one per member (E, L, ...).
        sampler : Draws blocks given their first index and their blankets, see BlockSampler.
        block   : Number of states B of a block.
        blanket : Number of known states C on each side of a block.
        shift   : Offset of the layout of the blocks.

    Returns:
        x : Trajectories after the cycle (E, L, ...).
    """

    x = x.clone()
    starts = block_layout(x.shape[1], block, blanket, shift)

    # Blocks of the same parity are conditionally independent given their blankets, as B >= C
    for parity in (0, 1):
        group = starts[parity::2]
        if not group:
            continue
        left = torch.stack([x[:, s - blanket : s] for s in group], dim=1)
        right = torch.stack([x[:, s + block : s + block + blanket] for s in group], dim=1)
        drawn = sampler(group, left, right)
        for n, s in enumerate(group):
            x[:, s : s + block] = drawn[:, n]

    return x


def gibbs_sampling(
    x: Tensor,
    sampler: BlockSampler,
    block: int,
    blanket: int,
    cycles: int,
    shift: bool = True,
    callback: Callable[[int, Tensor], None] | None = None,
) -> Tensor:
    r"""Sample trajectories by blocked Gibbs sampling, starting from an initial guess with known ends.

    Arguments:
        x        : Initial trajectories, their first and last C states being known (E, L, ...).
        sampler  : Draws blocks given their first index and their blankets, see BlockSampler.
        block    : Number of states B of a block.
        blanket  : Number of known states C on each side of a block.
        cycles   : Number of cycles T.
        shift    : Whether the layout is shifted by B // 2 every other cycle.
        callback : Called after each cycle with its number (from 1) and the trajectories, e.g. to save them.

    Returns:
        x : Trajectories after the last cycle (E, L, ...).
    """

    # Security
    assert cycles >= 1, f"ERROR - cycles must be at least 1, got {cycles}."

    for i in range(cycles):
        x = gibbs_cycle(x, sampler, block, blanket, (i % 2) * (block // 2) if shift else 0)
        if callback is not None:
            callback(i + 1, x)

    return x
