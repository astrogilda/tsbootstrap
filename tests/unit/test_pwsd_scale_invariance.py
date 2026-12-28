"""The automatic block length is a property of the shape of a series, not of its units."""

from __future__ import annotations

import numpy as np
import pytest

from tsbootstrap import bootstrap
from tsbootstrap.block.pwsd import optimal_block_length
from tsbootstrap.methods import MovingBlock

BASE = np.random.default_rng(7).normal(size=500)


@pytest.mark.parametrize("scale", [1e-15, 1e-12, 1e-6, 1e-3, 1e3, 1e6])
def test_optimal_block_length_does_not_depend_on_the_units(scale):
    assert optimal_block_length(BASE * scale, kind="circular") == optimal_block_length(
        BASE, kind="circular"
    )
    assert optimal_block_length(BASE * scale, kind="stationary") == pytest.approx(
        optimal_block_length(BASE, kind="stationary")
    )


def test_a_constant_series_still_gets_the_smallest_block_length():
    assert optimal_block_length(np.full(500, 3.0), kind="circular") == 1
    assert optimal_block_length(np.full(500, 3.0), kind="stationary") == pytest.approx(1.0)


def test_resampled_indices_are_the_same_for_a_rescaled_series():
    spec = MovingBlock(block_length="auto")
    big = np.asarray(bootstrap(BASE, method=spec, n_bootstraps=3, random_state=0).indices())
    small = np.asarray(
        bootstrap(BASE * 1e-9, method=spec, n_bootstraps=3, random_state=0).indices()
    )

    assert np.array_equal(big, small)
