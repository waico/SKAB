"""Unit and invariant tests for core.adaptive_pump."""

from __future__ import annotations

import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from core.adaptive_pump import (  # noqa: E402
    AdaptivePumpMonitor,
    PumpMonitorConfig,
    causal_rising_edges,
    extract_pump_features,
)


def _synthetic_pump(n: int = 1600, seed: int = 7, mode: str = "4d") -> np.ndarray:
    rng = np.random.default_rng(seed)
    flow = 100.0 + rng.normal(0.0, 0.5, size=n)
    a1 = 0.20 + rng.normal(0.0, 0.004, size=n)
    a2 = 0.25 + rng.normal(0.0, 0.004, size=n)
    amps = 2.50 + rng.normal(0.0, 0.15, size=n)
    volts = 230.0 + rng.normal(0.0, 2.0, size=n)
    return extract_pump_features(flow, a1, a2, amps, volts, mode=mode)


def test_strict_causality() -> None:
    X = _synthetic_pump(900, seed=1, mode="4d")
    cutoff = 250
    X_mut = X.copy()
    X_mut[400 + cutoff + 1 :] += 50.0
    for score_mode in ("mahalanobis", "conformal_fisher"):
        for rule in ("smooth", "clipped", "static"):
            cfg = PumpMonitorConfig(mode="4d", score_mode=score_mode, update_rule=rule)
            al1, ev1, sc1 = AdaptivePumpMonitor(cfg).fit_predict(X, train_size=400)
            al2, ev2, sc2 = AdaptivePumpMonitor(cfg).fit_predict(X_mut, train_size=400)
            assert np.array_equal(al1[: cutoff + 1], al2[: cutoff + 1])
            assert np.array_equal(ev1[: cutoff + 1], ev2[: cutoff + 1])
            assert np.allclose(sc1[: cutoff + 1], sc2[: cutoff + 1], atol=0.0, rtol=0.0)


def test_quantized_and_constant_channels() -> None:
    rng = np.random.default_rng(11)
    n = 700
    flow = np.full(n, 32.0)
    flow[50] = 31.0
    flow[550:650] = 29.0
    a1 = 0.027 + rng.normal(0.0, 0.0005, size=n)
    a2 = 0.040 + rng.normal(0.0, 0.0005, size=n)
    amps = 1.0 + rng.normal(0.0, 0.05, size=n)
    volts = np.full(n, 230.0)
    X = extract_pump_features(flow, a1, a2, amps, volts, mode="4d")
    al, ev, sc = AdaptivePumpMonitor(PumpMonitorConfig(mode="4d")).fit_predict(X, train_size=400)
    assert np.all(np.isfinite(sc))
    assert al[160:240].mean() > 0.90
    assert ev.sum() >= 1


def test_drift_quiet_and_fault_fires() -> None:
    X = _synthetic_pump(1600, seed=3, mode="4d")
    X[400:, 0] += np.linspace(0.0, 0.6, 1200)
    al_drift, _, _ = AdaptivePumpMonitor(PumpMonitorConfig(mode="4d")).fit_predict(X, train_size=400)
    assert al_drift.mean() < 0.05

    X_fault = X.copy()
    X_fault[900:1020, 1] += 0.08
    al_fault, ev_fault, _ = AdaptivePumpMonitor(PumpMonitorConfig(mode="4d")).fit_predict(X_fault, train_size=400)
    assert al_fault[510:615].mean() > 0.95
    assert ev_fault[500:530].sum() == 1


def test_causal_rising_edges() -> None:
    flags = np.array([0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1])
    ev = causal_rising_edges(flags, min_run=2, cooldown=5)
    assert ev.tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1]


def main() -> None:
    for fn in (
        test_strict_causality,
        test_quantized_and_constant_channels,
        test_drift_quiet_and_fault_fires,
        test_causal_rising_edges,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL TESTS PASSED.")


if __name__ == "__main__":
    main()
