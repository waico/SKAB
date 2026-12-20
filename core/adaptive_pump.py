"""Strictly causal, unsupervised pump-monitoring anomaly detector for SKAB.

Uses only core hydraulic, mechanical, and electrical channels:
  - Volume Flow RateRMS (Q)
  - Combined RMS vibration magnitude: sqrt(Accelerometer1RMS^2 + Accelerometer2RMS^2)
  - Current (I) and Voltage (V), either separately ("4d") or as apparent power I*V ("3d")

Motor Temperature, Thermocouple, and coarse-quantized Pressure are excluded by default
because they exhibit slow thermal drift or coarse step quantization relative to the loop.

Two scoring modes are supported (zero training labels, zero magic fudge multipliers):
  - "mahalanobis": robust location/scale + analytical Ledoit-Wolf shrinkage covariance
  - "conformal_fisher": distribution-free empirical two-sided rank p-values combined via
    Fisher's statistic (-2 * sum(log(p_j)))

Dependencies: NumPy and Python standard library only.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PumpMonitorConfig:
    """Standard statistical and time-scale configuration."""

    mode: str = "4d"  # "2d", "3d", or "4d"
    score_mode: str = "mahalanobis"  # "mahalanobis" or "conformal_fisher"
    update_rule: str = "smooth"  # "smooth", "clipped", or "static"
    include_vib_std: bool = False  # append 10-sample rolling std of combined vibration
    smooth_window: int = 10  # causal rolling median window (samples; 10 s at 1 Hz)
    quantile: float = 0.99  # empirical baseline threshold quantile
    adapt_tau: float = 300.0  # drift-tracking time constant (samples; 300 s at 1 Hz)
    clip_sigma: float = 1.0  # max residual step (in sigma) for "clipped" updates
    train_clip_sigma: float = 6.0  # spike clamp used strictly for covariance estimation
    hold_samples: int = 1  # consecutive samples above threshold before raising alarm
    edge_min_run: int = 2  # causal confirmation length before emitting a change-point event
    edge_cooldown: int = 30  # minimum spacing between emitted change-point events


def _causal_rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    out = np.zeros(len(x), dtype=float)
    buf: deque[float] = deque(maxlen=window)
    for i, val in enumerate(x):
        buf.append(float(val))
        if len(buf) >= 2:
            out[i] = float(np.std(buf, ddof=0))
    return out


def extract_pump_features(
    flow: np.ndarray,
    accel1: np.ndarray,
    accel2: np.ndarray,
    current: np.ndarray,
    voltage: np.ndarray,
    mode: str = "4d",
    include_vib_std: bool = False,
    vib_std_window: int = 10,
) -> np.ndarray:
    """Build feature matrix from raw 1D sensor arrays (no label columns)."""
    q = np.asarray(flow, dtype=float)
    a1 = np.asarray(accel1, dtype=float)
    a2 = np.asarray(accel2, dtype=float)
    amps = np.asarray(current, dtype=float)
    volts = np.asarray(voltage, dtype=float)
    vib = np.sqrt(a1 * a1 + a2 * a2)
    va = amps * volts

    if mode == "2d":
        cols = [q, va]
    elif mode == "3d":
        cols = [q, vib, va]
    elif mode == "4d":
        cols = [q, vib, amps, volts]
    else:
        raise ValueError(f"Unsupported mode: {mode!r} (expected '2d', '3d', or '4d')")

    if include_vib_std:
        cols.append(_causal_rolling_std(vib, vib_std_window))
    return np.column_stack(cols)


def extract_from_dataframe(
    df,
    mode: str = "4d",
    include_vib_std: bool = False,
    vib_std_window: int = 10,
) -> np.ndarray:
    """Extract features from a SKAB-formatted DataFrame (ignores target columns)."""
    return extract_pump_features(
        flow=df["Volume Flow RateRMS"].to_numpy(dtype=float),
        accel1=df["Accelerometer1RMS"].to_numpy(dtype=float),
        accel2=df["Accelerometer2RMS"].to_numpy(dtype=float),
        current=df["Current"].to_numpy(dtype=float),
        voltage=df["Voltage"].to_numpy(dtype=float),
        mode=mode,
        include_vib_std=include_vib_std,
        vib_std_window=vib_std_window,
    )


def ledoit_wolf_diagonal_shrinkage(Z: np.ndarray) -> np.ndarray:
    """Analytical Ledoit-Wolf shrinkage toward a scaled identity target."""
    n, p = Z.shape
    if p == 1:
        return np.array([[max(float(np.var(Z, ddof=1)), 1e-6)]])
    sample_cov = np.cov(Z, rowvar=False)
    mu_eig = float(np.trace(sample_cov)) / p
    target = mu_eig * np.eye(p)
    Xc = Z - np.mean(Z, axis=0)
    b2_sum = 0.0
    for i in range(n):
        diff = np.outer(Xc[i], Xc[i]) - sample_cov
        b2_sum += float(np.sum(diff * diff))
    b2 = b2_sum / float(n * n)
    d2 = float(np.sum((sample_cov - target) ** 2))
    lam = float(np.clip(b2 / max(d2, 1e-12), 0.0, 1.0))
    cov = (1.0 - lam) * sample_cov + lam * target
    # Guard only against exact numerical singularity when a column is near-flat.
    min_eig = float(np.min(np.linalg.eigvalsh(cov)))
    if min_eig < 1e-6:
        cov = cov + (1e-6 - min_eig) * np.eye(p)
    return cov


def causal_rising_edges(
    alarms: np.ndarray,
    min_run: int = 2,
    cooldown: int = 30,
) -> np.ndarray:
    """Emit change-point events on sustained rising edges using only past samples.

    An event emitted at index ``i`` depends strictly on ``alarms[:i + 1]``.
    """
    arr = np.asarray(alarms, dtype=int)
    events = np.zeros(len(arr), dtype=int)
    run = 0
    in_alarm = False
    last_event = -10**9
    for i, flag in enumerate(arr):
        if flag:
            run += 1
            if not in_alarm and run >= min_run and (i - last_event) >= cooldown:
                events[i] = 1
                in_alarm = True
                last_event = i
        else:
            run = 0
            in_alarm = False
    return events


class AdaptivePumpMonitor:
    """Strictly causal Mahalanobis or conformal-rank detector with drift tracking."""

    def __init__(self, config: PumpMonitorConfig | None = None) -> None:
        self.config = config or PumpMonitorConfig()
        if self.config.score_mode not in ("mahalanobis", "conformal_fisher"):
            raise ValueError(f"Unsupported score_mode: {self.config.score_mode!r}")
        if self.config.update_rule not in ("smooth", "clipped", "static"):
            raise ValueError(f"Unsupported update_rule: {self.config.update_rule!r}")
        if self.config.smooth_window < 1:
            raise ValueError("smooth_window must be >= 1")
        if not (0.0 < self.config.quantile < 1.0):
            raise ValueError("quantile must be in (0, 1)")
        if self.config.adapt_tau <= 0.0 and self.config.update_rule != "static":
            raise ValueError("adapt_tau must be > 0 for adaptive update rules")

        self.median_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.keep_mask_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None
        self._abs_train_sorted: np.ndarray | None = None
        self.threshold_: float | None = None
        self._mu: np.ndarray | None = None
        self._score_buf: deque[float] = deque(maxlen=self.config.smooth_window)
        self._run_len: int = 0

    def _raw_score(self, r: np.ndarray) -> float:
        if self.config.score_mode == "mahalanobis":
            assert self.inv_cov_ is not None
            return float(r @ self.inv_cov_ @ r)
        assert self._abs_train_sorted is not None
        n_tr, p = self._abs_train_sorted.shape
        total = 0.0
        for j in range(p):
            cnt_ge = n_tr - int(np.searchsorted(self._abs_train_sorted[:, j], abs(r[j]), side="left"))
            pval = (cnt_ge + 1.0) / (n_tr + 1.0)
            total += np.log(pval)
        return float(-2.0 * total)

    def fit(self, X_train: np.ndarray) -> "AdaptivePumpMonitor":
        """Fit baseline statistics strictly on the healthy training prefix."""
        X = np.asarray(X_train, dtype=float)
        if X.ndim != 2 or X.shape[0] < 10:
            raise ValueError("X_train must be a 2D array with at least 10 rows")

        med = np.median(X, axis=0)
        mad = np.median(np.abs(X - med), axis=0) * 1.4826
        std = np.std(X, axis=0, ddof=1)
        # Fall back to std when a quantized sensor has MAD == 0 on steady baseline.
        scale = np.where(mad > 1e-12, mad, std)
        keep = scale > 1e-12
        if not np.any(keep):
            raise ValueError("All columns in X_train are constant")

        Z = (X[:, keep] - med[keep]) / scale[keep]
        self.median_ = med[keep]
        self.scale_ = scale[keep]
        self.keep_mask_ = keep

        if self.config.score_mode == "mahalanobis":
            Z_cov = np.clip(Z, -self.config.train_clip_sigma, self.config.train_clip_sigma)
            cov = ledoit_wolf_diagonal_shrinkage(Z_cov)
            self.inv_cov_ = np.linalg.inv(cov)
            self._abs_train_sorted = None
        else:
            self._abs_train_sorted = np.sort(np.abs(Z), axis=0)
            self.inv_cov_ = None

        raw_scores = np.array([self._raw_score(Z[i]) for i in range(Z.shape[0])], dtype=float)
        buf: deque[float] = deque(maxlen=self.config.smooth_window)
        sm_scores = np.empty(len(raw_scores), dtype=float)
        for i, val in enumerate(raw_scores):
            buf.append(float(val))
            sm_scores[i] = float(np.median(buf))

        self.threshold_ = float(np.quantile(sm_scores, self.config.quantile))
        self.reset_state(warmup_scores=raw_scores)
        return self

    def reset_state(self, warmup_scores: np.ndarray | None = None) -> None:
        """Reset online streaming state."""
        if self.median_ is None:
            raise RuntimeError("Monitor must be fit before calling reset_state")
        self._mu = np.zeros(self.median_.shape[0], dtype=float)
        self._score_buf = deque(maxlen=self.config.smooth_window)
        if warmup_scores is not None:
            for val in warmup_scores[-self.config.smooth_window :]:
                self._score_buf.append(float(val))
        self._run_len = 0

    def step(self, x: np.ndarray) -> tuple[float, int]:
        """Process one observation causally and return (smoothed_score, alarm)."""
        if self.median_ is None or self.scale_ is None or self.keep_mask_ is None:
            raise RuntimeError("Monitor must be fit before calling step")
        if self.threshold_ is None or self._mu is None:
            raise RuntimeError("Monitor state not initialized")

        z = (np.asarray(x, dtype=float)[self.keep_mask_] - self.median_) / self.scale_
        r = z - self._mu if self.config.update_rule != "static" else z
        raw_score = self._raw_score(r)
        self._score_buf.append(raw_score)
        sm_score = float(np.median(self._score_buf))

        hit = sm_score > self.threshold_
        self._run_len = self._run_len + 1 if hit else 0
        alarm = int(self._run_len >= self.config.hold_samples)

        if self.config.update_rule == "smooth":
            alpha = 1.0 / self.config.adapt_tau
            ratio = sm_score / max(self.threshold_, 1e-6)
            weight = 1.0 / (1.0 + ratio * ratio)
            self._mu = self._mu + (alpha * weight) * (z - self._mu)
        elif self.config.update_rule == "clipped":
            alpha = 1.0 / self.config.adapt_tau
            delta = np.clip(z - self._mu, -self.config.clip_sigma, self.config.clip_sigma)
            self._mu = self._mu + alpha * delta

        return sm_score, alarm

    def predict(
        self,
        X_stream: np.ndarray,
        return_scores: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run causal detection over a 2D array of post-baseline observations."""
        X = np.asarray(X_stream, dtype=float)
        alarms = np.zeros(X.shape[0], dtype=int)
        scores = np.zeros(X.shape[0], dtype=float)
        for i in range(X.shape[0]):
            scores[i], alarms[i] = self.step(X[i])
        if return_scores:
            return alarms, scores
        return alarms

    def fit_predict(
        self,
        X_all: np.ndarray,
        train_size: int = 400,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit on X_all[:train_size] and return (alarms, events, scores) on X_all[train_size:]."""
        X = np.asarray(X_all, dtype=float)
        if X.shape[0] <= train_size:
            raise ValueError("X_all must have more rows than train_size")
        self.fit(X[:train_size])
        alarms, scores = self.predict(X[train_size:], return_scores=True)
        events = causal_rising_edges(
            alarms,
            min_run=self.config.edge_min_run,
            cooldown=self.config.edge_cooldown,
        )
        return alarms, events, scores
