"""Vectorised block index generation for observation-resampling block bootstraps.

Each executor builds, for one replicate, an ``(n,)`` array of original-observation
indices by tiling resampled blocks, then materialises ``data[idx]``. Index
construction is fully vectorised (a starts matrix plus an offset range); there
are no per-block Python loops.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from tsbootstrap.block.pwsd import resolve_block_length
from tsbootstrap.dispatch import register_chunk_executor
from tsbootstrap.errors import Codes, MethodConfigError
from tsbootstrap.methods import (
    CircularBlock,
    LocalBlock,
    MovingBlock,
    NonOverlappingBlock,
    SeasonalBlock,
)
from tsbootstrap.rng import ReplicateStreams

_FLOAT64 = np.dtype(np.float64)
# Above this length a start plus an offset can overflow int32, so the sum is done in int64.
_INT32_SAFE_N = 2**30


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _effective_length(value: object, data: NDArray[np.float64], kind: str, n: int) -> int:
    """Resolve the integral block length (see :func:`resolve_block_length`)."""
    return int(resolve_block_length(value, data, kind=kind, stacklevel=4))  # type: ignore[arg-type]


def wrap_positions(
    starts: NDArray[np.integer], offsets: NDArray[np.integer], n: int
) -> NDArray[np.int32]:
    """Return ``(starts + offsets) mod n`` as int32, summing in int64.

    A start and an offset are each below ``n < 2**31``, but their sum can reach ``2n - 2``,
    which overflows int32 once ``n > 2**30``. Summing in int64 and reducing before the cast
    keeps every index exact for any ``n`` the int32 index contract admits.
    """
    total = starts.astype(np.int64) + offsets.astype(np.int64)
    total %= np.int64(n)
    return total.astype(np.int32)


def _moving_starts(
    rng: np.random.Generator, n: int, length: int, n_blocks: int
) -> NDArray[np.int32]:
    return rng.integers(0, n - length + 1, size=n_blocks, dtype=np.int32)


def _circular_starts(
    rng: np.random.Generator, n: int, length: int, n_blocks: int
) -> NDArray[np.int32]:
    return rng.integers(0, n, size=n_blocks, dtype=np.int32)


def _non_overlapping_starts(
    rng: np.random.Generator, n: int, length: int, n_blocks: int
) -> NDArray[np.int32]:
    n_full = max(1, n // length)
    return rng.integers(0, n_full, size=n_blocks, dtype=np.int32) * np.int32(length)


def add_mod_into(
    out: NDArray[np.int32], a: NDArray[np.int32], b: NDArray[np.int32], n: int
) -> None:
    """Write ``(a + b) mod n`` into the int32 array ``out`` (``a``, ``b`` in ``[0, n)``).

    Below ``2**30`` the sum fits int32, so one in-place add and one masked subtraction
    produce the result without a wider temporary. Larger ``n`` sums in int64 through
    :func:`wrap_positions`.
    """
    if n > _INT32_SAFE_N:
        out[...] = wrap_positions(a, b, n)
        return
    np.add(a, b, out=out)
    np.subtract(out, np.int32(n), out=out, where=out >= n)


def _batched_block(
    data: NDArray[np.float64],
    streams: ReplicateStreams,
    length: int,
    starts_fn: Callable[[np.random.Generator, int, int, int], NDArray[np.int32]],
    *,
    wrap: bool,
    sim_dtype: np.dtype[np.floating] = _FLOAT64,
    out_values: NDArray[np.floating] | None = None,
    out_indices: NDArray[np.int32] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.int32]]:
    """Draw the per-replicate block starts, gather ``(B, n[, d])`` of resampled blocks.

    The only per-generator work is the single ``starts_fn`` draw of ``n_blocks`` starts;
    the offset range and the broadcast are hoisted out of the loop and vectorised over the
    whole batch. ``wrap`` means circular blocks (a block may run off the end and resume at
    the start). The returned values are in ``sim_dtype``; the indices stay ``int32``.

    The gather copies each block as a length-contiguous run via a strided window view
    rather than gathering ``data[idx]`` element by element. Contiguous block copies are far
    friendlier to the cache and the hardware prefetcher than a scattered fancy-index gather
    (about 1.0x to 2.3x faster, largest for multivariate series and longer blocks), and the
    result is byte-identical because the starts and offsets are the same.

    The ``n // length`` full blocks of every replicate are written straight into
    ``out_values`` and ``out_indices`` (allocated here when not given) through reshaped
    views of the final arrays; the last partial block is written separately. No
    ``(B, n_blocks * length)`` intermediate and no trim copy exist.

    Indices are kept ``int32`` end to end (the producer guard in ``api._setup_run`` caps
    ``n_obs`` below ``2**31``, so every index fits without overflow).
    """
    n_obs = data.shape[0]
    n_rep = len(streams)
    n_blocks = _ceil_div(n_obs, length)
    n_full = n_obs // length
    tail = n_obs - n_full * length
    starts = np.empty((n_rep, n_blocks), dtype=np.int32)
    for b, g in enumerate(streams):
        starts[b] = starts_fn(g, n_obs, length, n_blocks)
    idx = out_indices if out_indices is not None else np.empty((n_rep, n_obs), dtype=np.int32)
    offset = np.arange(length, dtype=np.int32)
    cut = n_full * length
    if n_full:
        full_idx = idx[:, :cut].reshape(n_rep, n_full, length)
        if wrap:
            add_mod_into(full_idx, starts[:, :n_full, None], offset, n_obs)
        else:
            np.add(starts[:, :n_full, None], offset, out=full_idx)
    if tail:
        last = starts[:, n_full, None]
        if wrap:
            add_mod_into(idx[:, cut:], last, offset[:tail], n_obs)
        else:
            np.add(last, offset[:tail], out=idx[:, cut:])
    # For circular blocks a window can wrap past the end, so pad the source by length-1
    # observations from the front; a moving/non-overlapping window never overshoots.
    source = data if data.dtype == sim_dtype else data.astype(sim_dtype)
    if wrap and length > 1:
        source = np.concatenate([source, source[: length - 1]], axis=0)
    windows = sliding_window_view(source, length, axis=0)
    if data.ndim > 1:
        windows = np.moveaxis(windows, -1, 1)  # (W, d, length) -> (W, length, d)
    values = (
        out_values
        if out_values is not None
        else np.empty((n_rep, n_obs, *data.shape[1:]), dtype=sim_dtype)
    )
    if n_full:
        values[:, :cut].reshape(n_rep, n_full, length, *data.shape[1:])[...] = windows[
            starts[:, :n_full]
        ]
    if tail:
        values[:, cut:] = windows[starts[:, n_full]][:, :tail]
    return values, idx


@register_chunk_executor(MovingBlock)
def _moving(
    data: NDArray[np.float64],
    spec: MovingBlock,
    streams: ReplicateStreams,
    n_obs: int,
    sim_dtype: np.dtype[np.floating],
    out_values: NDArray[np.floating] | None = None,
    out_indices: NDArray[np.int32] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.int32]]:
    length = _effective_length(spec.block_length, data, "circular", n_obs)
    return _batched_block(
        data,
        streams,
        length,
        _moving_starts,
        wrap=False,
        sim_dtype=sim_dtype,
        out_values=out_values,
        out_indices=out_indices,
    )


@register_chunk_executor(CircularBlock)
def _circular(
    data: NDArray[np.float64],
    spec: CircularBlock,
    streams: ReplicateStreams,
    n_obs: int,
    sim_dtype: np.dtype[np.floating],
    out_values: NDArray[np.floating] | None = None,
    out_indices: NDArray[np.int32] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.int32]]:
    length = _effective_length(spec.block_length, data, "circular", n_obs)
    return _batched_block(
        data,
        streams,
        length,
        _circular_starts,
        wrap=True,
        sim_dtype=sim_dtype,
        out_values=out_values,
        out_indices=out_indices,
    )


@register_chunk_executor(NonOverlappingBlock)
def _non_overlapping(
    data: NDArray[np.float64],
    spec: NonOverlappingBlock,
    streams: ReplicateStreams,
    n_obs: int,
    sim_dtype: np.dtype[np.floating],
    out_values: NDArray[np.floating] | None = None,
    out_indices: NDArray[np.int32] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.int32]]:
    length = _effective_length(spec.block_length, data, "circular", n_obs)
    return _batched_block(
        data,
        streams,
        length,
        _non_overlapping_starts,
        wrap=False,
        sim_dtype=sim_dtype,
        out_values=out_values,
        out_indices=out_indices,
    )


def _local_half_width(bandwidth: object, n: int, n_starts: int) -> int:
    """Kernel half-width, in observations, for the local block bootstrap.

    ``bandwidth`` is the half-width as a fraction of the series length, or ``"auto"`` for
    ``1 / sqrt(n)``, which makes the half-width grow like ``sqrt(n)``. The half-width is at
    least one observation and never wider than the range of legal block starts.
    """
    half = (
        int(round(math.sqrt(n))) if bandwidth == "auto" else int(round(float(bandwidth) * n))  # type: ignore[arg-type]
    )
    return max(1, min(half, max(1, n_starts - 1)))


def _local_table(
    n: int, length: int, n_blocks: int, half: int
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Precompute the per-block candidate starts and their truncated triangular CDF.

    Block ``i`` is drawn from the starts within ``half`` observations of its own position
    ``i * length``, with weights falling off linearly to zero at the edge of the window.
    The kernel is truncated at the ends of the series (no wrap), so a block never runs
    past the last observation. Candidates outside the window carry zero weight and can
    never be drawn; the table is built once and shared by every replicate.
    """
    n_starts = max(1, n - length + 1)
    pos = np.minimum(np.arange(n_blocks, dtype=np.int64) * length, n_starts - 1)
    offsets = np.arange(-half, half + 1, dtype=np.int64)
    raw = pos[:, None] + offsets[None, :]
    inside = (raw >= 0) & (raw < n_starts)
    weights = np.where(inside, 1.0 - np.abs(offsets)[None, :] / (half + 1.0), 0.0)
    cand = np.clip(raw, 0, n_starts - 1).astype(np.int32)
    return cand, np.cumsum(weights, axis=1)


def _local_draw(
    rng: np.random.Generator, cand: NDArray[np.int32], cdf: NDArray[np.float64], n_blocks: int
) -> NDArray[np.int32]:
    """Draw one start per block from the precomputed local CDF (inverse-CDF sampling)."""
    rows = cdf[:n_blocks]
    u = rng.random(n_blocks) * rows[:, -1]
    picks = (rows < u[:, None]).sum(axis=1)
    np.minimum(picks, cand.shape[1] - 1, out=picks)
    return cand[np.arange(n_blocks), picks]


@register_chunk_executor(LocalBlock)
def _local(
    data: NDArray[np.float64],
    spec: LocalBlock,
    streams: ReplicateStreams,
    n_obs: int,
    sim_dtype: np.dtype[np.floating],
    out_values: NDArray[np.floating] | None = None,
    out_indices: NDArray[np.int32] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.int32]]:
    length = _effective_length(spec.block_length, data, "circular", n_obs)
    n_blocks = _ceil_div(n_obs, length)
    half = _local_half_width(spec.bandwidth, n_obs, n_obs - length + 1)
    cand, cdf = _local_table(n_obs, length, n_blocks, half)

    def starts_fn(g: np.random.Generator, _n: int, _length: int, nb: int) -> NDArray[np.int32]:
        return _local_draw(g, cand, cdf, nb)

    return _batched_block(
        data,
        streams,
        length,
        starts_fn,
        wrap=False,
        sim_dtype=sim_dtype,
        out_values=out_values,
        out_indices=out_indices,
    )


@register_chunk_executor(SeasonalBlock)
def _seasonal(
    data: NDArray[np.float64],
    spec: SeasonalBlock,
    streams: ReplicateStreams,
    n_obs: int,
    sim_dtype: np.dtype[np.floating],
    out_values: NDArray[np.floating] | None = None,
    out_indices: NDArray[np.int32] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.int32]]:
    length = _effective_length(spec.block_length, data, "circular", n_obs)
    period = spec.period
    n_starts = n_obs if spec.circular else n_obs - length + 1
    n_blocks = _ceil_div(n_obs, length)
    phases = (np.arange(n_blocks, dtype=np.int64) * length) % period
    max_phase = int(np.max(phases))
    if max_phase >= n_starts:
        raise MethodConfigError(
            f"SeasonalBlock(block_length={length}, period={period}, circular={spec.circular}) "
            f"has no valid start for seasonal phase {max_phase} with n_obs={n_obs} "
            f"(only {n_starts} valid block start(s)); reduce block_length or period, or set circular=True.",
            code=Codes.INVALID_PARAMETER,
            context={
                "block_length": length,
                "period": period,
                "n_obs": n_obs,
                "n_starts": n_starts,
            },
        )
    counts = (n_starts - 1 - phases) // period + 1

    def starts_fn(g: np.random.Generator, _n: int, _length: int, nb: int) -> NDArray[np.int32]:
        q = g.integers(0, counts[:nb], dtype=np.int64)
        return (phases[:nb] + q * period).astype(np.int32)

    return _batched_block(
        data,
        streams,
        length,
        starts_fn,
        wrap=spec.circular,
        sim_dtype=sim_dtype,
        out_values=out_values,
        out_indices=out_indices,
    )


__all__ = []
