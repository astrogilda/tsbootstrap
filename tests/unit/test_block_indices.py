"""Tests for block index generation (moving/circular/non-overlapping/stationary)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from tests._helpers.dgp import ar1
from tsbootstrap.api import bootstrap
from tsbootstrap.errors import Codes, MethodConfigError
from tsbootstrap.methods import (
    CircularBlock,
    LocalBlock,
    MovingBlock,
    NonOverlappingBlock,
    SeasonalBlock,
    StationaryBlock,
)

N = 60


def _full_blocks(idx: np.ndarray, length: int):
    n_full = len(idx) // length
    for b in range(n_full):
        yield idx[b * length : (b + 1) * length]


class TestMovingBlock:
    def test_moving_block_is_contiguous_without_wrap(self):
        x = np.arange(N, dtype=float)  # values == indices
        res = bootstrap(x, method=MovingBlock(block_length=5), n_bootstraps=8, random_state=0)
        for sample in res:
            idx = sample.values.astype(int)
            for block in _full_blocks(idx, 5):
                assert np.all(np.diff(block) == 1)  # contiguous, no wrap
                assert block[0] <= N - 5  # valid moving start

    def test_block_method_determinism(self):
        x = ar1(0.5, 80, 6)
        a = bootstrap(x, method=MovingBlock(block_length=6), n_bootstraps=8, random_state=7)
        b = bootstrap(x, method=MovingBlock(block_length=6), n_bootstraps=8, random_state=7)
        np.testing.assert_array_equal(a.values(), b.values())

    def test_explicit_block_length_over_n_raises(self):
        x = np.arange(20.0)
        with pytest.raises(MethodConfigError) as info:
            bootstrap(x, method=MovingBlock(block_length=25), n_bootstraps=2)
        assert info.value.code == Codes.BLOCK_LENGTH_GT_N


class TestCircularBlock:
    def test_circular_block_wraps(self):
        x = np.arange(N, dtype=float)
        res = bootstrap(x, method=CircularBlock(block_length=7), n_bootstraps=20, random_state=1)
        wrapped = False
        for sample in res:
            idx = sample.values.astype(int)
            for block in _full_blocks(idx, 7):
                assert np.all(np.diff(block) % N == 1)  # contiguous modulo n
                if np.any(np.diff(block) != 1):
                    wrapped = True
        assert wrapped  # with 20 reps a wrap should occur


class TestNonOverlappingBlock:
    def test_non_overlapping_blocks_start_on_grid(self):
        x = np.arange(N, dtype=float)
        res = bootstrap(
            x, method=NonOverlappingBlock(block_length=6), n_bootstraps=8, random_state=2
        )
        for sample in res:
            idx = sample.values.astype(int)
            for block in _full_blocks(idx, 6):
                assert block[0] % 6 == 0  # aligned to the fixed grid
                assert np.all(np.diff(block) == 1)


class TestStationaryBlock:
    def test_stationary_starts_are_random(self):
        # Stationary-bootstrap restart points must be genuinely random, not deterministic.
        x = np.arange(N, dtype=float)
        res = bootstrap(x, method=StationaryBlock(block_length=5), n_bootstraps=30, random_state=3)
        first_indices = {int(s.values[0]) for s in res}
        assert len(first_indices) > 5  # restart points are genuinely random

    def test_stationary_indices_valid_and_deterministic(self):
        x = ar1(0.6, N, 4)
        a = bootstrap(x, method=StationaryBlock(block_length=4), n_bootstraps=10, random_state=9)
        b = bootstrap(x, method=StationaryBlock(block_length=4), n_bootstraps=10, random_state=9)
        np.testing.assert_array_equal(a.values(), b.values())
        idx = a.indices()
        assert idx.min() >= 0 and idx.max() < N

    def test_block_bootstrap_preserves_mean_in_expectation(self):
        x = ar1(0.7, 300, 8)
        res = bootstrap(
            x, method=StationaryBlock(block_length=10), n_bootstraps=400, random_state=11
        )
        boot_means = res.values().mean(axis=1)
        assert abs(boot_means.mean() - x.mean()) < 0.15 * x.std()


class TestAutoBlockLength:
    def test_auto_block_length_default_runs_for_all_block_methods(self):
        x = ar1(0.7, 200, 5)
        for method in (MovingBlock(), CircularBlock(), StationaryBlock(), NonOverlappingBlock()):
            res = bootstrap(x, method=method, n_bootstraps=4, random_state=0)
            assert res.values().shape == (4, 200)


class TestWrapPositionsInt64:
    def test_wrap_is_exact_beyond_int32_sum(self):
        # n just under the int32 limit: start + offset overflows int32 before the modulo.
        from tsbootstrap.block.indices import wrap_positions

        n = 2**31 - 1
        starts = np.array([n - 1, n - 3, 5], dtype=np.int32)
        offsets = np.array([5, 2, 7], dtype=np.int32)
        got = wrap_positions(starts, offsets, n)
        assert got.dtype == np.int32
        np.testing.assert_array_equal(got, [4, n - 1, 12])


class TestLocalBlock:
    """Local block bootstrap: blocks drawn near their own position, no wrap."""

    def test_local_blocks_are_contiguous_and_never_wrap(self):
        x = np.arange(N, dtype=float)  # values == indices
        res = bootstrap(x, method=LocalBlock(block_length=5), n_bootstraps=8, random_state=0)
        for sample in res:
            idx = sample.values.astype(int)
            for block in _full_blocks(idx, 5):
                assert np.all(np.diff(block) == 1)  # contiguous, no wrap
                assert block[0] <= N - 5  # a legal non-wrapping start

    @staticmethod
    def _mean_distance_from_own_position(res, length: int) -> float:
        gaps = []
        for sample in res:
            idx = sample.values.astype(int)
            starts = idx[::length]
            pos = np.minimum(np.arange(len(starts)) * length, len(idx) - length)
            gaps.append(np.abs(starts - pos).mean())
        return float(np.mean(gaps))

    def test_blocks_stay_near_their_own_position(self):
        # The defining property: a local draw clusters around each block's own position,
        # while a moving block draw is uniform over every legal start.
        x = np.arange(400.0)
        length = 8
        local = bootstrap(
            x, method=LocalBlock(block_length=length), n_bootstraps=20, random_state=3
        )
        uniform = bootstrap(
            x, method=MovingBlock(block_length=length), n_bootstraps=20, random_state=3
        )
        local_gap = self._mean_distance_from_own_position(local, length)
        uniform_gap = self._mean_distance_from_own_position(uniform, length)
        assert local_gap < 0.25 * uniform_gap

    def test_narrow_bandwidth_hugs_the_original_position(self):
        x = np.arange(200.0)
        res = bootstrap(
            x, method=LocalBlock(block_length=4, bandwidth=0.001), n_bootstraps=10, random_state=5
        )
        for sample in res:
            idx = sample.values.astype(int)
            starts = idx[::4]
            pos = np.minimum(np.arange(len(starts)) * 4, len(idx) - 4)
            assert np.abs(starts - pos).max() <= 1

    def test_wide_bandwidth_is_defined_and_bounded(self):
        x = np.arange(100.0)
        res = bootstrap(
            x, method=LocalBlock(block_length=5, bandwidth=1.0), n_bootstraps=4, random_state=2
        )
        assert res.values().shape == (4, 100)

    def test_local_block_is_deterministic_per_seed(self):
        x = ar1(0.5, 80, 6)
        a = bootstrap(x, method=LocalBlock(block_length=6), n_bootstraps=8, random_state=7)
        b = bootstrap(x, method=LocalBlock(block_length=6), n_bootstraps=8, random_state=7)
        np.testing.assert_array_equal(a.values(), b.values())
        c = bootstrap(x, method=LocalBlock(block_length=6), n_bootstraps=8, random_state=8)
        assert not np.array_equal(a.values(), c.values())

    def test_auto_bandwidth_runs(self):
        x = ar1(0.7, 200, 5)
        res = bootstrap(x, method=LocalBlock(), n_bootstraps=4, random_state=0)
        assert res.values().shape == (4, 200)

    def test_multivariate_runs(self):
        x = np.column_stack([ar1(0.6, 120, 1), ar1(0.4, 120, 2)])
        res = bootstrap(x, method=LocalBlock(block_length=6), n_bootstraps=3, random_state=1)
        assert res.values().shape == (3, 120, 2)

    @pytest.mark.parametrize("bandwidth", [0, -0.5, 1.5, float("inf")])
    def test_bandwidth_out_of_range_raises(self, bandwidth):
        with pytest.raises(ValidationError):
            LocalBlock(bandwidth=bandwidth)

    def test_bandwidth_rejects_bool(self):
        with pytest.raises(ValidationError):
            LocalBlock(bandwidth=True)

    def test_explicit_block_length_over_n_raises(self):
        x = np.arange(20.0)
        with pytest.raises(MethodConfigError) as info:
            bootstrap(x, method=LocalBlock(block_length=25), n_bootstraps=2)
        assert info.value.code == Codes.BLOCK_LENGTH_GT_N

    def test_metadata_names_the_method(self):
        from tsbootstrap.metadata import metadata_for

        meta = metadata_for(LocalBlock())
        assert meta.name == "local_block"
        assert meta.preserves_temporal_dependence is True


class TestSeasonalBlock:
    """Generalized seasonal block bootstrap (Dudek et al. 2014)."""

    @pytest.mark.parametrize(("length", "period"), [(5, 12), (7, 4), (4, 4), (3, 1)])
    def test_seasonal_phase_alignment_every_observation(self, length: int, period: int):
        # Block length need not be a multiple of period; every resampled index
        # must still match the target position's seasonal phase mod period.
        n = 73
        x = np.arange(n, dtype=float)
        res = bootstrap(
            x,
            method=SeasonalBlock(block_length=length, period=period),
            n_bootstraps=12,
            random_state=0,
        )
        expected_phase = np.arange(n) % period
        for sample in res:
            idx = sample.indices
            assert idx is not None
            assert idx.shape == (n,)
            np.testing.assert_array_equal(idx % period, expected_phase)
            for block in _full_blocks(idx, length):
                assert np.all(np.diff(block) == 1)
                assert block[0] <= n - length

    def test_preserves_deterministic_seasonal_cycle(self):
        period = 12
        n = 84
        cycle = np.arange(n, dtype=float) % period
        res = bootstrap(
            cycle,
            method=SeasonalBlock(block_length=5, period=period),
            n_bootstraps=8,
            random_state=4,
        )
        for sample in res:
            np.testing.assert_array_equal(sample.values, cycle)

    def test_circular_seasonal_block_wraps_and_aligns_starts(self):
        n = 60  # multiple of period=12
        period = 12
        length = 7
        x = np.arange(n, dtype=float)
        res = bootstrap(
            x,
            method=SeasonalBlock(block_length=length, period=period, circular=True),
            n_bootstraps=20,
            random_state=1,
        )
        wrapped = False
        expected_phase = np.arange(n) % period
        for sample in res:
            idx = sample.indices
            assert idx is not None
            np.testing.assert_array_equal(idx % period, expected_phase)
            for block in _full_blocks(idx, length):
                assert np.all(np.diff(block) % n == 1)
                if np.any(np.diff(block) != 1):
                    wrapped = True
        assert wrapped

    def test_seasonal_block_is_deterministic_per_seed(self):
        x = ar1(0.5, 96, 6)
        a = bootstrap(
            x, method=SeasonalBlock(block_length=5, period=12), n_bootstraps=8, random_state=7
        )
        b = bootstrap(
            x, method=SeasonalBlock(block_length=5, period=12), n_bootstraps=8, random_state=7
        )
        np.testing.assert_array_equal(a.values(), b.values())
        np.testing.assert_array_equal(a.indices(), b.indices())
        c = bootstrap(
            x, method=SeasonalBlock(block_length=5, period=12), n_bootstraps=8, random_state=8
        )
        assert not np.array_equal(a.values(), c.values())

    def test_auto_block_length_and_multivariate_shapes(self):
        x1d = ar1(0.6, 120, 1)
        res1d = bootstrap(x1d, method=SeasonalBlock(period=12), n_bootstraps=5, random_state=0)
        assert res1d.values().shape == (5, 120)
        assert res1d.indices().shape == (5, 120)

        x2d = np.column_stack([ar1(0.6, 120, 1), ar1(0.4, 120, 2)])
        res2d = bootstrap(
            x2d,
            method=SeasonalBlock(block_length=5, period=12),
            n_bootstraps=4,
            random_state=1,
        )
        assert res2d.values().shape == (4, 120, 2)
        assert res2d.indices().shape == (4, 120)

    @pytest.mark.parametrize("period", [0, -1, -12])
    def test_invalid_period_raises(self, period: int):
        with pytest.raises(ValidationError):
            SeasonalBlock(period=period)

    def test_period_rejects_bool(self):
        with pytest.raises(ValidationError):
            SeasonalBlock(period=True)

    def test_explicit_block_length_over_n_raises(self):
        x = np.arange(20.0)
        with pytest.raises(MethodConfigError) as info:
            bootstrap(x, method=SeasonalBlock(block_length=25, period=4), n_bootstraps=2)
        assert info.value.code == Codes.BLOCK_LENGTH_GT_N

    def test_missing_phase_start_raises(self):
        x = np.arange(10.0)
        with pytest.raises(MethodConfigError) as info:
            bootstrap(x, method=SeasonalBlock(block_length=8, period=5), n_bootstraps=2)
        assert info.value.code == Codes.INVALID_PARAMETER

    def test_metadata_names_the_method(self):
        from tsbootstrap.metadata import metadata_for

        meta = metadata_for(SeasonalBlock(period=12))
        assert meta.name == "seasonal_block"
        assert meta.preserves_temporal_dependence is True
