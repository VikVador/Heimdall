r"""Tiled evaluation of a local network along the longitude, to bound its memory at full resolution."""

__all__ = [
    "tiled",
]

import torch

from collections.abc import Callable, Iterator, Sequence
from torch import Tensor


def tile_indices(width: int, tiles: int, halo: int, device: torch.device) -> Iterator[Tensor]:
    r"""List the columns read by each tile: its own columns and a halo on each side, wrapping around the globe.

    Arguments:
        width  : Number of columns W of the grid.
        tiles  : Number of tiles, W being a multiple of it.
        halo   : Number of columns read on each side of a tile.
        device : Device of the indices.

    Returns:
        indices : Columns of each tile (W / tiles + 2 halo,), from the west to the east.
    """

    # Security
    assert width % tiles == 0, f"ERROR - The {width} columns must split into {tiles} tiles."
    assert 0 <= halo <= width // 2, f"ERROR - The halo must be in [0, {width // 2}], got {halo}."

    size = width // tiles
    for start in range(0, width, size):
        yield torch.arange(start - halo, start + size + halo, device=device) % width


def crop(y: Tensor, columns: int, halo: int) -> Tensor:
    r"""Remove the halo of the output of a tile, whose resolution may differ from the one of its input.

    Arguments:
        y       : Output of a tile (..., X').
        columns : Number of columns read by the tile, halo included.
        halo    : Number of input columns of the halo, on each side.

    Returns:
        y : Output of the columns of the tile itself.
    """

    # Security
    assert (halo * y.shape[-1]) % columns == 0, (
        f"ERROR - A halo of {halo} columns does not fall on the output grid ({columns} -> {y.shape[-1]})."
    )

    cut = halo * y.shape[-1] // columns

    return y[..., cut : y.shape[-1] - cut]


class Tiled(torch.autograd.Function):
    r"""Creates the tiled evaluation of a function, its gradients being computed again one tile at a time."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        function: Callable[[Tensor], Tensor],
        tiles: int,
        halo: int,
        x: Tensor,
        *parameters: Tensor,
    ) -> Tensor:
        r"""Evaluate the function on each tile, without keeping any activation.

        Arguments:
            function   : Local function of fields (B, C, ..., X), whose last axis is the periodic longitude.
            tiles      : Number of tiles along the longitude.
            halo       : Number of columns read on each side of a tile, at least the reach of the function.
            x          : Fields (B, C, ..., X).
            parameters : Trained parameters of the function, the others receiving no gradient.

        Returns:
            y : Output of the function on the whole grid (B, C', ..., X').
        """

        ctx.function, ctx.tiles, ctx.halo = function, tiles, halo
        ctx.autocast = torch.is_autocast_enabled(x.device.type)
        ctx.save_for_backward(x, *parameters)

        outputs = []
        for index in tile_indices(x.shape[-1], tiles, halo, x.device):
            outputs.append(crop(function(x.index_select(-1, index)), len(index), halo))

        return torch.cat(outputs, dim=-1)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad: Tensor
    ) -> tuple[Tensor | None, ...]:
        r"""Evaluate the function again on each tile, with its activations, to bring the gradients back.

        Arguments:
            grad : Gradient of the loss with respect to the output (B, C', ..., X').

        Returns:
            grads : Gradients with respect to the fields and to the trained parameters, None for the other inputs.
        """

        x, *parameters = ctx.saved_tensors
        needs = ctx.needs_input_grad[3:]
        wanted = [i for i, need in enumerate(needs) if need]
        grads = [
            torch.zeros_like(v) if need else None
            for v, need in zip((x, *parameters), needs, strict=True)
        ]
        size = grad.shape[-1] // ctx.tiles

        for n, index in enumerate(tile_indices(x.shape[-1], ctx.tiles, ctx.halo, x.device)):
            with (
                torch.enable_grad(),
                torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=ctx.autocast),
            ):
                tile = x.index_select(-1, index).detach().requires_grad_(needs[0])
                y = crop(ctx.function(tile), len(index), ctx.halo)
            sources = [(tile, *parameters)[i] for i in wanted]
            values = torch.autograd.grad(
                y, sources, grad[..., n * size : (n + 1) * size].to(y.dtype), allow_unused=True
            )
            for i, value in zip(wanted, values, strict=True):
                if value is None:
                    continue
                if i == 0:
                    grads[0].index_add_(-1, index, value.to(grads[0].dtype))
                else:
                    grads[i] += value
            del tile, y, values

        return (None, None, None, *grads)


def tiled(
    function: Callable[[Tensor], Tensor],
    x: Tensor,
    parameters: Sequence[Tensor],
    tiles: int,
    halo: int,
) -> Tensor:
    r"""Evaluate a local function tile by tile along the periodic longitude, as on the whole grid but in less memory.

    Arguments:
        function   : Local function of fields (B, C, ..., X), e.g. the first levels of a convolutional encoder.
        x          : Fields (B, C, ..., X).
        parameters : Parameters of the function that are trained.
        tiles      : Number of tiles along the longitude, 1 for the whole grid at once.
        halo       : Number of columns read on each side of a tile, at least the reach of the function: the output
                     is then the one of the whole grid.

    Returns:
        y : Output of the function (B, C', ..., X').
    """

    if tiles == 1:
        return function(x)

    return Tiled.apply(function, tiles, halo, x, *parameters)
