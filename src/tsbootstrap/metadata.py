"""Machine-readable metadata for every method, keyed by spec type.

This is the introspection surface that ``diagnose()`` and tooling read to reason
about which method fits a series and what each guarantees. It is data, not a
string factory: dispatch keys off the concrete spec type, not a name.
"""

from __future__ import annotations

from dataclasses import dataclass

from tsbootstrap.methods import (
    IID,
    CircularBlock,
    FrequencyDomain,
    LocalBlock,
    MovingBlock,
    NonOverlappingBlock,
    ResidualBootstrap,
    SeasonalBlock,
    SieveAR,
    StationaryBlock,
    TaperedBlock,
)


@dataclass(frozen=True, slots=True)
class MethodMetadata:
    """Declarative facts about a bootstrap method."""

    name: str
    assumptions: tuple[str, ...]
    supports_multivariate: bool
    supports_exog: bool
    supports_indices: bool  # produces original-observation indices (OOB-capable)
    supports_oob: bool
    preserves_temporal_dependence: bool
    references: tuple[str, ...]
    complexity: str
    failure_modes: tuple[str, ...]


METHODS: dict[type, MethodMetadata] = {
    IID: MethodMetadata(
        name="iid",
        assumptions=("exchangeability (no serial dependence)",),
        supports_multivariate=True,
        supports_exog=False,
        supports_indices=True,
        supports_oob=True,
        preserves_temporal_dependence=False,
        references=("Efron 1979",),
        complexity="O(B*n)",
        failure_modes=("invalid under serial dependence; baseline only",),
    ),
    MovingBlock: MethodMetadata(
        name="moving_block",
        assumptions=("stationarity", "weak dependence"),
        supports_multivariate=True,
        supports_exog=False,
        supports_indices=True,
        supports_oob=True,
        preserves_temporal_dependence=True,
        references=("Kunsch 1989", "Liu-Singh 1992"),
        complexity="O(B*n)",
        failure_modes=("sensitive to block length", "edge effects"),
    ),
    CircularBlock: MethodMetadata(
        name="circular_block",
        assumptions=("stationarity", "weak dependence"),
        supports_multivariate=True,
        supports_exog=False,
        supports_indices=True,
        supports_oob=True,
        preserves_temporal_dependence=True,
        references=("Politis-Romano 1992",),
        complexity="O(B*n)",
        failure_modes=("sensitive to block length",),
    ),
    LocalBlock: MethodMetadata(
        name="local_block",
        assumptions=("slowly varying (locally stationary)", "weak local dependence"),
        supports_multivariate=True,
        supports_exog=False,
        supports_indices=True,
        supports_oob=True,
        preserves_temporal_dependence=True,
        references=("Paparoditis-Politis 2002",),
        complexity="O(B*n)",
        failure_modes=("sensitive to block length and bandwidth",),
    ),
    SeasonalBlock: MethodMetadata(
        name="seasonal_block",
        assumptions=("periodic stationarity (cyclostationarity)", "weak dependence"),
        supports_multivariate=True,
        supports_exog=False,
        supports_indices=True,
        supports_oob=True,
        preserves_temporal_dependence=True,
        references=("Dudek-Leskow-Paparoditis-Politis 2014",),
        complexity="O(B*n)",
        failure_modes=("sensitive to block length; requires known seasonal period",),
    ),
    StationaryBlock: MethodMetadata(
        name="stationary_block",
        assumptions=("stationarity", "weak dependence"),
        supports_multivariate=True,
        supports_exog=False,
        supports_indices=True,
        supports_oob=True,
        preserves_temporal_dependence=True,
        references=("Politis-Romano 1994",),
        complexity="O(B*n)",
        failure_modes=("sensitive to expected block length",),
    ),
    NonOverlappingBlock: MethodMetadata(
        name="non_overlapping_block",
        assumptions=("stationarity", "weak dependence"),
        supports_multivariate=True,
        supports_exog=False,
        supports_indices=True,
        supports_oob=True,
        preserves_temporal_dependence=True,
        references=("Carlstein 1986",),
        complexity="O(B*n)",
        failure_modes=("higher variance than overlapping blocks",),
    ),
    TaperedBlock: MethodMetadata(
        name="tapered_block",
        assumptions=("stationarity", "weak dependence"),
        supports_multivariate=True,
        supports_exog=False,
        supports_indices=True,
        supports_oob=True,
        preserves_temporal_dependence=True,
        references=("Paparoditis-Politis 2001",),
        complexity="O(B*n)",
        failure_modes=("requires correct window energy normalization",),
    ),
    FrequencyDomain: MethodMetadata(
        name="frequency_domain",
        assumptions=("stationarity", "linear dependence captured by the spectrum"),
        supports_multivariate=True,
        supports_exog=False,
        supports_indices=False,
        supports_oob=False,
        preserves_temporal_dependence=True,
        references=("Theiler et al. 1992",),
        complexity="O(B*n*log(n))",
        failure_modes=(
            "nonlinear dependence is not preserved",
            "deterministic trends leak into low frequencies",
        ),
    ),
    ResidualBootstrap: MethodMetadata(
        name="residual",
        assumptions=("correctly specified AR/ARIMA/VAR model", "stable (non-explosive) dynamics"),
        supports_multivariate=True,
        supports_exog=False,
        supports_indices=False,
        supports_oob=False,
        preserves_temporal_dependence=True,
        references=(
            "Efron-Tibshirani 1993",
            "Kreiss-Lahiri 2012",
            "Wu 1986 (wild innovations)",
            "Mammen 1993 (wild innovations)",
            "Davidson-Flachaire 2008 (Rademacher default)",
            "Shao 2010 (block-wild innovations)",
        ),
        complexity="O(B*n*p) AR; O(B*n*p*d^2) VAR",
        failure_modes=("model misspecification", "near-unit-root instability"),
    ),
    SieveAR: MethodMetadata(
        name="sieve_ar",
        assumptions=("linear process admitting an AR(inf) representation",),
        supports_multivariate=False,
        supports_exog=False,
        supports_indices=False,
        supports_oob=False,
        preserves_temporal_dependence=True,
        references=("Buhlmann 1997", "Kreiss 1992"),
        complexity="O(B*n*p_hat)",
        failure_modes=("poor order selection", "near-unit-root instability"),
    ),
}


def metadata_for(spec: object) -> MethodMetadata:
    """Return the :class:`MethodMetadata` for a method spec instance."""
    return METHODS[type(spec)]


__all__ = ["MethodMetadata", "METHODS", "metadata_for"]
