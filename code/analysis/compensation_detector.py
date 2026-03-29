"""
compensation_detector.py — Detect energy compensation in pruned models.

Correlates per-layer PyTorch timing data with epi-meter power traces
to identify whether remaining attention heads compensate for removed ones.

This is the unique contribution of this paper: dual-stream correlation
between internal model timing and external power measurement.

Status: Skeleton — awaiting measurement data.

Author: Francisco Abner, YOSO-YAi LLC
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class CompensationType(Enum):
    """Classification of compensation behavior."""
    NONE = "none"               # Energy drops proportionally
    PARTIAL = "partial"         # Energy drops less than expected
    FULL = "full"               # Energy unchanged despite fewer heads
    SPEEDUP = "speedup"         # Same power but faster → fewer joules


@dataclass
class CompensationResult:
    """Result of compensation analysis for one pruning config."""
    surgery_id: str
    prune_pct: float
    expected_energy_delta_pct: float    # Expected reduction (negative)
    measured_energy_delta_pct: float    # Actual reduction (negative if saved)
    compensation_gap_pct: float         # |expected - measured| / |expected|
    compensation_type: CompensationType
    slowest_layer_before: int           # Layer with longest execution (baseline)
    slowest_layer_after: int            # Layer with longest execution (pruned)
    layers_that_slowed: list[int]       # Layers that got slower after pruning
    layers_that_sped_up: list[int]      # Layers that got faster


def classify_compensation(
    expected_delta: float,
    measured_delta: float,
    threshold_partial: float = 0.3,
    threshold_full: float = 0.8,
) -> CompensationType:
    """
    Classify compensation type based on expected vs measured energy change.

    Args:
        expected_delta: Expected energy reduction (negative percentage).
        measured_delta: Measured energy reduction (negative percentage).
        threshold_partial: Gap fraction above which it's "partial" compensation.
        threshold_full: Gap fraction above which it's "full" compensation.
    """
    if expected_delta == 0:
        return CompensationType.NONE

    gap = 1.0 - (measured_delta / expected_delta)

    if gap < threshold_partial:
        return CompensationType.NONE
    elif gap < threshold_full:
        return CompensationType.PARTIAL
    else:
        return CompensationType.FULL


def analyze_layer_timing_shift(
    baseline_timing: dict[int, float],
    pruned_timing: dict[int, float],
) -> tuple[list[int], list[int]]:
    """
    Compare per-layer timing before and after pruning.

    Returns:
        Tuple of (layers_that_slowed, layers_that_sped_up).
        A layer "slowed" if it takes >5% longer after pruning.
    """
    slowed = []
    sped_up = []
    for layer_idx in baseline_timing:
        if layer_idx not in pruned_timing:
            sped_up.append(layer_idx)  # Layer removed entirely
            continue
        baseline_ms = baseline_timing[layer_idx]
        pruned_ms = pruned_timing[layer_idx]
        change = (pruned_ms - baseline_ms) / baseline_ms
        if change > 0.05:
            slowed.append(layer_idx)
        elif change < -0.05:
            sped_up.append(layer_idx)
    return slowed, sped_up


if __name__ == "__main__":
    print("compensation_detector.py")
    print("Status: Skeleton — awaiting measurement data (May 2026)")
    print()
    print("Compensation types:")
    for ct in CompensationType:
        print(f"  {ct.value}")
