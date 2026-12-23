r"""Processor: from the surface observations of a block of days and the ocean states known on each side of the
block, the average velocity of a flow from noise to the ocean states of the block, in latent space.

The processor is trained as an improved MeanFlow (heimdall.model.meanflow): it reads a noisy version of the states
of the block and two times, and returns the average velocity between them, so that the states are generated in one
or a few evaluations.
"""

__all__ = [
    "AlignedProcessor",
    "AxialRoPE",
    "GroupAttention",
    "GroupBlock",
    "MultiheadCrossAttention",
    "attention",
    "date_features",
    "explicit_attention",
    "layout_indices",
    "regrid_coordinates",
    "time_features",
    "token_positions",
    "window_days_layout",
    "window_layout",
]

import math
import torch
import torch.nn as nn

from azula.nn.utils import checkpoint
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import Tensor
from typing import Any

# Number of coordinates of a token: latitude, longitude, depth and time
POSITION_CHANNELS = 4

# Whether the attention runs with the fused kernels of PyTorch, and the queries of an explicit attention handled at once
FUSED = True
QUERIES = 2048


@contextmanager
def explicit_attention() -> Iterator[None]:
    r"""Run the attention with explicit products instead of the fused kernels, which have no forward derivative."""

    global FUSED
    FUSED = False
    try:
        yield
    finally:
        FUSED = True


def attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
    r"""Compute a scaled dot-product attention, with the fused kernels of PyTorch or with explicit products.

    Arguments:
        q    : Queries (*, L, C).
        k    : Keys (*, M, C).
        v    : Values (*, M, C).
        mask : Keys each query may attend, boolean broadcastable to (*, L, M), None for every key.

    Returns:
        x : Attended values (*, L, C).
    """

    if FUSED:
        return nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    # The queries are handled a few at a time, the weights of every pair of tokens not fitting in memory at once
    outputs = []
    for start in range(0, q.shape[-2], QUERIES):
        weights = q[..., start : start + QUERIES, :] @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        if mask is not None:
            rows = mask if mask.shape[-2] == 1 else mask[..., start : start + QUERIES, :]
            weights = weights.masked_fill(~rows, -torch.inf)
        outputs.append(weights.softmax(dim=-1) @ v)

    return torch.cat(outputs, dim=-2)


def integer_frequencies(n: int, max_frequency: float) -> Tensor:
    r"""Compute n distinct integer frequencies, spread geometrically from 1 to max_frequency.

    Arguments:
        n             : Number of frequencies.
        max_frequency : Highest frequency.

    Returns:
        frequencies : Integer frequencies, strictly increasing (n,).
    """

    frequencies = torch.logspace(0, math.log10(max_frequency), n).round()
    for i in range(1, n):
        frequencies[i] = max(frequencies[i], frequencies[i - 1] + 1)

    return frequencies


class AxialRoPE(nn.Module):
    r"""Creates the rotary angles of tokens from their latitude, longitude, depth and time, periodic in longitude.

    Each pair of channels of a head rotates with one coordinate. The longitude only rotates at integer frequencies,
    so that a token at the longitude λ + 2π has the same angles as a token at λ.

    References:
        | RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)
        | https://arxiv.org/abs/2104.09864

        | Rotary Position Embedding for Vision Transformer (Heo et al., 2024)
        | https://arxiv.org/abs/2403.13298

    Arguments:
        channels        : Number of channels of the tokens H × C.
        attention_heads : Number of attention heads H.
        max_frequency   : Highest frequency of the latitude and the longitude [1/rad].
    """

    def __init__(self, channels: int, attention_heads: int, max_frequency: float = 64.0) -> None:
        super().__init__()

        pairs = channels // attention_heads // 2
        assert pairs >= 8, f"ERROR - A head needs at least 16 channels, got {2 * pairs}."

        # Three eighths of the pairs for the latitude and the longitude each, one eighth for the depth and the time
        n_lat, n_z, n_t = 3 * pairs // 8, pairs // 8, pairs // 8
        n_lon = pairs - n_lat - n_z - n_t

        # The depth (latent levels) and the time (days) span a few units, hence lower frequencies
        frequencies = torch.zeros(pairs, POSITION_CHANNELS)
        frequencies[:n_lat, 0] = torch.logspace(0, math.log10(max_frequency), n_lat)
        frequencies[n_lat : n_lat + n_lon, 1] = integer_frequencies(n_lon, max_frequency)
        frequencies[n_lat + n_lon : pairs - n_t, 2] = torch.logspace(
            -math.log10(4), math.log10(math.pi), n_z
        )
        frequencies[pairs - n_t :, 3] = torch.logspace(-math.log10(4), math.log10(math.pi), n_t)

        # Every head sees every coordinate
        self.register_buffer(
            "frequencies", frequencies.repeat(attention_heads, 1), persistent=False
        )

    def forward(self, pos: Tensor) -> Tensor:
        r"""Compute the rotary angles of tokens.

        Arguments:
            pos : Latitude [rad], longitude [rad], depth [level] and time [day] of the tokens (*, L, 4).

        Returns:
            theta : Rotary angles of the tokens (*, L, H × C / 2).
        """

        # The angles reach hundreds of radians, so they are computed in float32 even under autocast
        with torch.autocast(device_type=pos.device.type, enabled=False):
            return pos.float() @ self.frequencies.T


def rotate(x: Tensor, theta: Tensor) -> Tensor:
    r"""Rotate each pair of channels of a token by its angle, as apply_rope of azula.

    Arguments:
        x     : Tokens (*, C).
        theta : Rotary angles (*, C / 2).

    Returns:
        x : Rotated tokens (*, C).
    """

    x = x.unflatten(-1, (-1, 2))
    real, imag = x[..., 0], x[..., 1]
    cos, sin = torch.cos(theta), torch.sin(theta)

    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2)


class MultiheadCrossAttention(nn.Module):
    r"""Creates a multi-head cross-attention layer, the queries coming from tokens x, the keys and values from tokens y.

    Arguments:
        channels        : Number of channels of the tokens H × C.
        attention_heads : Number of attention heads H.
        qk_norm         : Whether to normalize the queries and the keys (RMS) or not.
        rope            : Rotary angles of the tokens from their positions, None for no rotary embedding.
    """

    def __init__(
        self,
        channels: int,
        attention_heads: int = 1,
        qk_norm: bool = True,
        rope: nn.Module | None = None,
    ) -> None:
        super().__init__()

        assert channels % attention_heads == 0, (
            f"ERROR - {channels} channels cannot be split in {attention_heads} heads."
        )

        self.q_proj = nn.Linear(channels, channels)
        self.kv_proj = nn.Linear(channels, 2 * channels)
        self.y_proj = nn.Linear(channels, channels, bias=False)

        if qk_norm:
            self.qk_norm = nn.RMSNorm(
                channels // attention_heads, elementwise_affine=False, eps=1e-5
            )
        else:
            self.qk_norm = nn.Identity()

        self.rope = rope
        self.heads = attention_heads

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        pos_x: Tensor | None = None,
        pos_y: Tensor | None = None,
    ) -> Tensor:
        r"""Update the tokens x with the information of the tokens y.

        Arguments:
            x     : Query tokens (*, L, H × C).
            y     : Key and value tokens (*, M, H × C).
            pos_x : Positions of the query tokens (*, L, P), needed with a rotary embedding.
            pos_y : Positions of the key and value tokens (*, M, P), needed with a rotary embedding.

        Returns:
            x : Output tokens (*, L, H × C).
        """

        q = rearrange(self.q_proj(x), "... L (H C) -> ... H L C", H=self.heads)
        k, v = rearrange(self.kv_proj(y), "... M (n H C) -> n ... H M C", n=2, H=self.heads)
        q, k = self.qk_norm(q), self.qk_norm(k)

        if self.rope is not None:
            q = rotate(q, rearrange(self.rope(pos_x), "... L (H C) -> ... H L C", H=self.heads))
            k = rotate(k, rearrange(self.rope(pos_y), "... M (H C) -> ... H M C", H=self.heads))

            # The rotation runs in float32, the attention in the dtype of the values (fused kernels)
            q, k = q.to(v.dtype), k.to(v.dtype)

        x = attention(q, k, v)
        x = rearrange(x, "... H L C -> ... L (H C)")

        return self.y_proj(x)


def token_positions(coords: Tensor, days: Sequence[int]) -> Tensor:
    r"""Stack the coordinates of the tokens of a grid over days.

    Arguments:
        coords : Latitude, longitude and depth of the tokens of a grid (L, 3).
        days   : Day of each copy of the grid, 0 being the first day of the block.

    Returns:
        pos : Latitude, longitude, depth and time of the tokens, day after day (len(days) × L, 4).
    """

    time = torch.as_tensor(list(days), dtype=coords.dtype, device=coords.device)
    time = time.repeat_interleave(len(coords))[:, None]

    return torch.cat([coords.repeat(len(time) // len(coords), 1), time], dim=1)


def time_features(t: Tensor, features: int = 64) -> Tensor:
    r"""Encode times in [0, 1] with sin and cos at geometric frequencies, as the timestep embedding of DiT.

    Arguments:
        t        : Times (B,).
        features : Number of features, even.

    Returns:
        features : Sin and cos of the times (B, features).
    """

    frequencies = torch.exp(
        -math.log(1e4) * torch.arange(features // 2, device=t.device) / (features // 2)
    )
    angle = 1e3 * t[:, None].float() * frequencies

    return torch.cat([angle.sin(), angle.cos()], dim=1)


def window_layout(days: int, lat: int, lon: int, window: int, shifted: bool) -> Tensor:
    r"""Group the tokens of a grid into square windows, for each day separately, as in Swin.

    The shifted windows are moved by half a window: down in latitude, with padding at the poles, and along the
    longitude, with a wrap-around, so that the windows of the two edges of a global grid meet.

    Arguments:
        days    : Number of days T of the grid.
        lat     : Number of tokens Y along the latitude.
        lon     : Number of tokens X along the longitude.
        window  : Number of tokens W along each side of a window.
        shifted : Whether the windows are shifted by half a window or not.

    Returns:
        groups : Index of the tokens of each window in the order of flatten (T, Y, X), -1 for padding (G, W × W).
    """

    assert window > 0, f"ERROR - window must be positive, got {window}."

    shift = window // 2 if shifted else 0
    ids = torch.arange(days * lat * lon).view(days, lat, lon).roll(shift, dims=2)

    grid = torch.full(
        (days, math.ceil((lat + shift) / window) * window, math.ceil(lon / window) * window), -1
    )
    grid[:, shift : shift + lat, :lon] = ids

    groups = rearrange(grid, "T (nY Y) (nX X) -> (T nY nX) (Y X)", Y=window, X=window)

    return groups[(groups >= 0).any(dim=1)]


class GroupAttention(nn.Module):
    r"""Creates a multi-head self-attention within groups of tokens (windows or columns), padding masked.

    Arguments:
        channels        : Number of channels of the tokens H × C.
        attention_heads : Number of attention heads H.
    """

    def __init__(self, channels: int, attention_heads: int) -> None:
        super().__init__()

        assert channels % attention_heads == 0, (
            f"ERROR - {channels} channels cannot be split in {attention_heads} heads."
        )

        self.qkv_proj = nn.Linear(channels, 3 * channels)
        self.y_proj = nn.Linear(channels, channels)
        self.qk_norm = nn.RMSNorm(channels // attention_heads, elementwise_affine=False, eps=1e-5)
        self.heads = attention_heads

    def forward(self, x: Tensor, theta: Tensor, mask: Tensor) -> Tensor:
        r"""Update the tokens of each group with the tokens of the same group.

        Arguments:
            x     : Tokens gathered in groups (B, G, L, H × C).
            theta : Rotary angles of the tokens (G, L, H × C / 2).
            mask  : Whether each token is real (True) or padding (G, L).

        Returns:
            x : Output tokens (B, G, L, H × C).
        """

        batch = len(x)

        q, k, v = rearrange(self.qkv_proj(x), "B G L (n H C) -> n B G H L C", n=3, H=self.heads)
        q, k = self.qk_norm(q), self.qk_norm(k)

        theta = rearrange(theta, "G L (H C) -> G H L C", H=self.heads)
        q, k = rotate(q, theta).to(v.dtype), rotate(k, theta).to(v.dtype)

        # The padding is never attended, each group holding at least one real token
        attn_mask = mask[None, :, None, None, :].expand(batch, -1, -1, -1, -1)
        x = attention(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), attn_mask.flatten(0, 1))
        x = rearrange(x, "(B G) H L C -> B G L (H C)", B=batch)

        return self.y_proj(x)


class GroupBlock(nn.Module):
    r"""Creates a transformer block whose attention acts within groups of tokens, modulated by a vector (adaLN-Zero).

    Arguments:
        channels        : Number of channels of the tokens.
        mod_features    : Number of modulating features D.
        attention_heads : Number of attention heads.
        ffn_factor      : Hidden channels of the FFN, as a multiple of channels.
        checkpointing   : Whether to recompute the activations in the backward pass or not.
        rope            : Rotary angles of a cross-attention to other tokens after the attention, None for none.
    """

    def __init__(
        self,
        channels: int,
        mod_features: int,
        attention_heads: int = 8,
        ffn_factor: int = 4,
        checkpointing: bool = False,
        rope: nn.Module | None = None,
    ) -> None:
        super().__init__()

        self.norm = nn.LayerNorm(channels, elementwise_affine=False, eps=1e-5)
        self.attn = GroupAttention(channels, attention_heads)
        self.ffn = nn.Sequential(
            nn.Linear(channels, ffn_factor * channels),
            nn.GELU(),
            nn.Linear(ffn_factor * channels, channels),
        )

        # Each block starts as the identity, as in DiT
        self.ada_zero = nn.Sequential(
            nn.Linear(mod_features, 6 * channels),
            Rearrange("... (n C) -> n ... 1 C", n=6),
        )
        self.ada_zero[0].weight.data.mul_(1e-2)
        self.ada_zero[0].bias.data.zero_()

        if rope is None:
            self.mca = None
        else:
            self.mca = MultiheadCrossAttention(channels, attention_heads, rope=rope)
            self.ada_cross = nn.Sequential(
                nn.Linear(mod_features, 3 * channels),
                Rearrange("... (n C) -> n ... 1 C", n=3),
            )
            self.ada_cross[0].weight.data.mul_(1e-2)
            self.ada_cross[0].bias.data.zero_()

        self.checkpointing = checkpointing

    def _forward(
        self,
        x: Tensor,
        mod: Tensor,
        theta: Tensor,
        groups: Tensor,
        mask: Tensor,
        back: Tensor,
        y: Tensor | None = None,
        pos: Tensor | None = None,
        pos_y: Tensor | None = None,
    ) -> Tensor:
        r"""Update tokens with an attention within groups, an optional cross-attention and an FFN.

        Arguments:
            x      : Tokens (B, N, C).
            mod    : Modulation vectors (B, D).
            theta  : Rotary angles of the tokens of each group (G, L, C / 2).
            groups : Index of the tokens of each group in x, N for padding (G, L).
            mask   : Whether each token of a group is real (G, L).
            back   : Index of each token of x in the flattened groups (N,).
            y      : Tokens attended by the cross-attention (B, M, C), None without cross-attention.
            pos    : Positions of the tokens x (N, 4), needed with y.
            pos_y  : Positions of the tokens y (M, 4), needed with y.

        Returns:
            x : Updated tokens (B, N, C).
        """

        a1, b1, c1, a2, b2, c2 = self.ada_zero(mod)

        # The tokens are gathered in groups, padded with a zero token, then put back in their order
        z = (a1 + 1) * self.norm(x) + b1
        z = torch.cat([z, z.new_zeros(len(z), 1, z.shape[-1])], dim=1)[:, groups]
        z = self.attn(z, theta, mask).flatten(1, 2)[:, back]

        x = x + c1 * z
        if y is not None:
            a3, b3, c3 = self.ada_cross(mod)
            x = x + c3 * self.mca((a3 + 1) * self.norm(x) + b3, self.norm(y), pos, pos_y)
        x = x + c2 * self.ffn((a2 + 1) * self.norm(x) + b2)

        return x

    def forward(
        self,
        x: Tensor,
        mod: Tensor,
        theta: Tensor,
        groups: Tensor,
        mask: Tensor,
        back: Tensor,
        y: Tensor | None = None,
        pos: Tensor | None = None,
        pos_y: Tensor | None = None,
    ) -> Tensor:
        r"""Update tokens with an attention within groups, an optional cross-attention and an FFN.

        Arguments:
            x      : Tokens (B, N, C).
            mod    : Modulation vectors (B, D).
            theta  : Rotary angles of the tokens of each group (G, L, C / 2).
            groups : Index of the tokens of each group in x, N for padding (G, L).
            mask   : Whether each token of a group is real (G, L).
            back   : Index of each token of x in the flattened groups (N,).
            y      : Tokens attended by the cross-attention (B, M, C), None without cross-attention.
            pos    : Positions of the tokens x (N, 4), needed with y.
            pos_y  : Positions of the tokens y (M, 4), needed with y.

        Returns:
            x : Updated tokens (B, N, C).
        """

        # Without gradients (validation, forward derivatives of the MeanFlow), there is nothing to recompute
        if self.checkpointing and torch.is_grad_enabled():
            return checkpoint(self._forward, reentrant=not self.training)(
                x, mod, theta, groups, mask, back, y, pos, pos_y
            )

        return self._forward(x, mod, theta, groups, mask, back, y, pos, pos_y)


def layout_indices(groups: Tensor, tokens: int) -> tuple[Tensor, Tensor, Tensor]:
    r"""Compute the indices to gather tokens into groups, and to put them back in their order.

    Arguments:
        groups : Index of the tokens of each group, -1 for padding (G, L).
        tokens : Number of tokens N.

    Returns:
        groups : Index of the tokens of each group, N for padding (G, L).
        mask   : Whether each token of a group is real (G, L).
        back   : Index of each token in the flattened groups (N,).
    """

    mask = groups >= 0
    flat = groups[mask]

    # Security
    assert torch.equal(flat.sort().values, torch.arange(tokens)), (
        "ERROR - Each token must be in exactly one group."
    )

    back = torch.empty(tokens, dtype=torch.long)
    back[flat] = torch.arange(groups.numel()).view_as(groups)[mask]

    return torch.where(mask, groups, tokens), mask, back


def window_days_layout(days: int, lat: int, lon: int, window: int, shifted: bool) -> Tensor:
    r"""Group the tokens of a grid into square windows holding every day, shifted as in window_layout.

    Arguments:
        days    : Number of days T of the grid.
        lat     : Number of tokens Y along the latitude.
        lon     : Number of tokens X along the longitude.
        window  : Number of tokens W along each side of a window.
        shifted : Whether the windows are shifted by half a window or not.

    Returns:
        groups : Index of the tokens of each window in the order of flatten (T, Y, X), -1 for padding (G, T × W × W).
    """

    groups = window_layout(1, lat, lon, window, shifted)[:, None]
    offsets = (torch.arange(days) * lat * lon)[None, :, None]

    return torch.where(groups >= 0, groups + offsets, -1).flatten(1)


def regrid_coordinates(
    source: Sequence[float],
    target: Sequence[float],
    shape: Sequence[int],
) -> Tensor:
    r"""Compute where the cell centers of a target grid lie in a source grid, as the grid of grid_sample.

    Arguments:
        source : Southern, northern, western and eastern edges of the source grid [°].
        target : Southern, northern, western and eastern edges of the target grid [°].
        shape  : Shape of the target grid (Y, X).

    Returns:
        grid : Longitude and latitude of each target cell in the source grid, -1 and 1 at its edges (Y, X, 2).
    """

    south, north, west, east = target
    lat = south + (torch.arange(shape[0], dtype=torch.float64) + 0.5) * (north - south) / shape[0]
    lon = west + (torch.arange(shape[1], dtype=torch.float64) + 0.5) * (east - west) / shape[1]

    south, north, west, east = source
    y = 2 * (lat - south) / (north - south) - 1
    x = 2 * (lon - west) / (east - west) - 1

    return torch.stack(torch.meshgrid(x, y, indexing="xy"), dim=-1).float()


def date_features(dates: Sequence[str]) -> Tensor:
    r"""Encode the day of the year of dates with sin and cos, over a year and over half a year.

    Arguments:
        dates : Date strings 'YYYY-MM-DD' (B,).

    Returns:
        features : Sin and cos of 2π d / 365.25 and of 4π d / 365.25, d the day of the year (B, 4).
    """

    days = torch.tensor([date.fromisoformat(d).timetuple().tm_yday for d in dates])
    angle = 2 * math.pi * days[:, None] * torch.tensor([1.0, 2.0]) / 365.25

    return torch.cat([angle.sin(), angle.cos()], dim=1)


class AlignedProcessor(nn.Module):
    r"""Creates a processor whose states and observations lie on one latent grid, in two streams of window blocks.

    Every source is put on a common grid (e.g. the latent grid of the states): the states are padded with rows at the poles,
    the coarser observations are upsampled (bilinear). A token is a patch of cells of one day holding, for the
    states, the latents of every level, the ocean fraction of each level, the position and whether the day is
    known; for the observations,
    the latents and the coverage of every source and the position. A missing or hidden observation is 0 with a
    coverage of 0, and the states of the block are their noisy version at the time t of the flow.

    Both streams attend within windows of tokens holding every day, shifted by half a window every other block.
    Each state block then attends to every observation token (cross-attention), so that no information goes from
    the states to the observations. Every block is modulated by the two times of the flow and the date (adaLN-Zero).

    Arguments:
        state           : Latent grid of the states, {"shape": (C, Z, Y, X), "extent": (S, N, W, E)}.
        observations    : Latent grid of each observation source, {name: {"shape": (C, Y, X), "extent"}}.
        grid            : Common grid, {"shape": (Y, X), "extent": (S, N, W, E)}, whose rows hold those of the states.
        block           : Number of days B of the block, whose states are predicted.
        blanket         : Number of known states C on each side of the block.
        hid_channels    : Number of channels of the tokens.
        hid_blocks      : Number of blocks of each stream.
        attention_heads : Number of attention heads.
        window          : Number of tokens along each side of a window.
        patch           : Number of cells along each side of a token.
        mod_features    : Number of features of the embedding of the two times of the flow.
        cond_features   : Number of features of the conditioning vector (the date), appended to this embedding.
        kwargs          : Keyword arguments of GroupBlock (ffn_factor, checkpointing).
    """

    def __init__(
        self,
        state: dict[str, Any],
        observations: dict[str, dict[str, Any]],
        grid: dict[str, Any],
        block: int = 5,
        blanket: int = 1,
        hid_channels: int = 1024,
        hid_blocks: int = 16,
        attention_heads: int = 16,
        window: int = 8,
        patch: int = 2,
        mod_features: int = 256,
        cond_features: int = 4,
        **kwargs,
    ) -> None:
        super().__init__()

        lat_channels, levels, *shape = state["shape"]
        south, north, west, east = grid["extent"]
        lat, lon = grid["shape"]

        # The rows of the states are rows of the common grid, up to a small fraction of a cell
        offset = (state["extent"][0] - south) * lat / (north - south)

        # Security
        assert block > 0 and blanket > 0, (
            f"ERROR - block and blanket must be positive, got {block}, {blanket}."
        )
        assert abs(offset - round(offset)) < 0.05, (
            f"ERROR - The rows of the states are not rows of the grid, offset of {offset} rows."
        )
        assert round(offset) + shape[0] <= lat and shape[1] == lon, (
            f"ERROR - The states {shape} do not fit in the grid {grid['shape']}."
        )

        self.block = block
        self.blanket = blanket
        self.state_shape = (lat_channels, levels, *shape)
        self.offset = round(offset)
        self.patch = patch
        self.mod_features = mod_features
        self.cond_features = cond_features
        self.grid = (lat, lon)
        self.tokens_grid = (math.ceil(lat / patch), math.ceil(lon / patch))
        self.tokens = math.prod(self.tokens_grid)
        self.sources = {name: config["shape"] for name, config in observations.items()}

        # Fraction of ocean of each latent level of the states, set from the land/sea mask before training
        self.register_buffer("ocean", torch.zeros(levels, *shape))

        # Where each cell of the grid lies in the grid of each observation source, if they differ
        for name, config in observations.items():
            if tuple(config["shape"][1:]) != (lat, lon) or tuple(config["extent"]) != tuple(
                grid["extent"]
            ):
                coords = regrid_coordinates(config["extent"], grid["extent"], (lat, lon))
                self.register_buffer(f"regrid_{name}", coords, persistent=False)

        # Sin and cos of the latitude and the longitude of each cell
        y = torch.deg2rad(south + (torch.arange(lat) + 0.5) * (north - south) / lat)
        x = torch.deg2rad(west + (torch.arange(lon) + 0.5) * (east - west) / lon)
        y, x = torch.meshgrid(y, x, indexing="ij")
        self.register_buffer(
            "position", torch.stack([y.sin(), y.cos(), x.sin(), x.cos()]), persistent=False
        )

        # Tokenizers of the states (latents, ocean fractions, position, known flag) and of the observations (latents,
        # coverage, position)
        channels_state = (lat_channels * levels + levels + 4 + 1) * patch**2
        channels_obs = (sum(s[0] + 1 for s in self.sources.values()) + 4) * patch**2
        self.state_proj = nn.Linear(channels_state, hid_channels)
        self.obs_proj = nn.Linear(channels_obs, hid_channels)

        # Latitude, longitude, depth (0) and day of each token, the days of the block starting at 0
        centers = [(torch.arange(n) + 0.5) * patch for n in self.tokens_grid]
        coords = torch.cartesian_prod(
            torch.zeros(1),
            torch.deg2rad(south + centers[0] * (north - south) / lat),
            torch.deg2rad(west + centers[1] * (east - west) / lon),
        )[:, [1, 2, 0]]
        days = list(range(-blanket, block + blanket))
        self.register_buffer("pos_state", token_positions(coords, days), persistent=False)
        self.register_buffer("pos_obs", token_positions(coords, range(block)), persistent=False)

        # Windows of every day, and the same windows shifted, for each stream
        for stream, n in (("state", len(days)), ("obs", block)):
            for shifted in (False, True):
                groups = window_days_layout(n, *self.tokens_grid, window, shifted)
                indices = layout_indices(groups, n * self.tokens)
                for key, value in zip(("groups", "mask", "back"), indices, strict=True):
                    self.register_buffer(f"{stream}_{int(shifted)}_{key}", value, persistent=False)

        # Embedding of the time t of the noisy states and of the interval s - t the average velocity spans
        self.time_proj = nn.Sequential(
            nn.Linear(2 * 64, mod_features), nn.SiLU(), nn.Linear(mod_features, mod_features)
        )

        self.rope = AxialRoPE(hid_channels, attention_heads)
        features = mod_features + cond_features
        self.blocks_obs = nn.ModuleList([
            GroupBlock(hid_channels, features, attention_heads, **kwargs)
            for _ in range(hid_blocks)
        ])
        self.blocks_state = nn.ModuleList([
            GroupBlock(hid_channels, features, attention_heads, rope=self.rope, **kwargs)
            for _ in range(hid_blocks)
        ])

        # Output layer of DiT, modulated by the times and the date
        self.out_norm = nn.RMSNorm(hid_channels, elementwise_affine=False, eps=1e-5)
        self.out_ada_zero = nn.Sequential(
            nn.Linear(features, 2 * hid_channels),
            Rearrange("... (n C) -> n ... 1 C", n=2),
        )
        self.out_ada_zero[0].weight.data.mul_(1e-2)
        self.out_ada_zero[0].bias.data.zero_()
        self.out_proj = nn.Linear(hid_channels, lat_channels * levels * patch**2)
        self.out_proj.weight.data.mul_(1e-2)
        self.out_proj.bias.data.zero_()

    def first_guess(self, x_left: Tensor, x_right: Tensor, batch: int = 1) -> Tensor:
        r"""Compute a first guess of the block, linear in time between its two sides, as a floor to beat.

        Arguments:
            x_left  : States of the C days before the block (B, C, C_z, Z, Y, X).
            x_right : States of the C days after the block (B, C, C_z, Z, Y, X).
            batch   : Number of samples B, unused.

        Returns:
            x_init : First guess of the states of the block (B, B_k, C_z, Z, Y, X).
        """

        weights = torch.arange(1, self.block + 1, device=x_left.device) / (self.block + 1)
        weights = weights.reshape(1, -1, *[1] * (x_left.dim() - 2)).to(x_left.dtype)

        return x_left[:, -1:] + weights * (x_right[:, :1] - x_left[:, -1:])

    def patchify(self, x: Tensor) -> Tensor:
        r"""Cut grids into tokens of patch × patch cells, the grid padded with zeros at its northern and eastern edges.

        Arguments:
            x : Grids (B, T, C, Y, X) on the common grid.

        Returns:
            h : Tokens, day after day (B, T × Y' × X', C × patch × patch).
        """

        rows, cols = (n * self.patch - m for n, m in zip(self.tokens_grid, self.grid, strict=True))
        x = nn.functional.pad(x, (0, cols, 0, rows))

        return rearrange(x, "B T C (Y p) (X q) -> B (T Y X) (C p q)", p=self.patch, q=self.patch)

    def tokenize_states(self, x_t: Tensor, x_left: Tensor, x_right: Tensor) -> Tensor:
        r"""Tokenize the states of the window, the days of the block being noisy.

        Arguments:
            x_t     : Noisy states of the block (B, B_k, C_z, Z, Y, X).
            x_left  : States of the C days before the block (B, C, C_z, Z, Y, X).
            x_right : States of the C days after the block (B, C, C_z, Z, Y, X).

        Returns:
            h : Tokens of the states, day after day (B, (C + B_k + C) × N, D).
        """

        batch, days = len(x_left), 2 * self.blanket + self.block
        x = torch.cat([x_left, x_t, x_right], dim=1)
        x = torch.cat(
            [x.flatten(2, 3), self.ocean.expand(batch, days, *self.ocean.shape).to(x)], dim=2
        )

        # The rows of the states are put in the common grid, the rows beyond being 0
        rows = self.grid[0] - self.offset - x.shape[-2]
        x = nn.functional.pad(x, (0, 0, self.offset, rows))
        x = torch.cat([x, self.position.expand(batch, days, *self.position.shape).to(x)], dim=2)

        # A flag tells the known days from the noisy days of the block
        known = x.new_ones(days)
        known[self.blanket : self.blanket + self.block] = 0
        x = torch.cat([x, known.view(1, days, 1, 1, 1).expand(batch, days, 1, *self.grid)], dim=2)

        return self.state_proj(self.patchify(x))

    def tokenize_observations(self, y: dict[str, Tensor], batch: int) -> Tensor:
        r"""Tokenize the observations of the days of the block, a source not given being 0 with a coverage of 0.

        Arguments:
            y     : Latent observations and coverage of each source (B, B_k, C + 1, Y, X), 0 on a missing day.
            batch : Number of samples B.

        Returns:
            h : Tokens of the observations, day after day (B, B_k × N, D).
        """

        device = self.position.device
        fields = []
        for name, (channels, *_) in self.sources.items():
            if name not in y:
                fields.append(
                    torch.zeros(batch, self.block, channels + 1, *self.grid, device=device)
                )
                continue

            v = y[name].float()
            if hasattr(self, f"regrid_{name}"):
                coords = getattr(self, f"regrid_{name}").expand(batch * self.block, -1, -1, -1)
                v = nn.functional.grid_sample(
                    v.flatten(0, 1),
                    coords,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                ).unflatten(0, (batch, self.block))
            fields.append(v)

        fields.append(self.position.expand(batch, self.block, *self.position.shape))

        return self.obs_proj(self.patchify(torch.cat(fields, dim=2)))

    def forward(
        self,
        x_t: Tensor,
        t: Tensor,
        s: Tensor,
        x_left: Tensor,
        x_right: Tensor,
        y: dict[str, Tensor],
        cond: Tensor,
    ) -> Tensor:
        r"""Compute the average velocity of the states of the block between two times of the flow.

        Arguments:
            x_t     : Noisy states of the block at the time t (B, B_k, C_z, Z, Y, X).
            t       : Time of the noisy states, 0 for noise and 1 for states (B,).
            s       : Time the average velocity leads to, s >= t (B,).
            x_left  : States of the C days before the block (B, C, C_z, Z, Y, X).
            x_right : States of the C days after the block (B, C, C_z, Z, Y, X).
            y       : Latent observations and coverage of each source (B, B_k, C + 1, Y, X), {} for none.
            cond    : Conditioning vector of each sample (B, D_c), the date.

        Returns:
            u : Average velocity of the states of the block from t to s (B, B_k, C_z, Z, Y, X).
        """

        batch = len(x_left)

        h = self.tokenize_states(x_t, x_left, x_right)
        h_o = self.tokenize_observations(y, batch)
        mod = self.time_proj(
            torch.cat([time_features(t), time_features(s - t)], dim=1).to(h.dtype)
        )
        mod = torch.cat([mod, cond.to(mod)], dim=1)

        layouts = {}
        for stream, pos in (("state", self.pos_state), ("obs", self.pos_obs)):
            theta = self.rope(pos)
            theta = torch.cat([theta, theta.new_zeros(1, theta.shape[-1])])
            for shifted in (0, 1):
                groups, mask, back = (
                    getattr(self, f"{stream}_{shifted}_{k}") for k in ("groups", "mask", "back")
                )
                layouts[stream, shifted] = (theta[groups], groups, mask, back)

        # The observations are updated by their own stream only, then read by the states
        for i, (block_obs, block_state) in enumerate(
            zip(self.blocks_obs, self.blocks_state, strict=True)
        ):
            h_o = block_obs(h_o, mod, *layouts["obs", i % 2])
            h = block_state(h, mod, *layouts["state", i % 2], h_o, self.pos_state, self.pos_obs)

        # The tokens of the block are turned back into the latent grids of the states
        h = h[:, self.blanket * self.tokens : (self.blanket + self.block) * self.tokens]
        a, b = self.out_ada_zero(mod)
        h = self.out_proj((a + 1) * self.out_norm(h) + b)

        ty, tx = self.tokens_grid
        x = rearrange(
            h, "B (T Y X) (C p q) -> B T C (Y p) (X q)", Y=ty, X=tx, p=self.patch, q=self.patch
        )
        x = x[..., self.offset : self.offset + self.state_shape[2], : self.state_shape[3]]

        return x.unflatten(2, self.state_shape[:2])
