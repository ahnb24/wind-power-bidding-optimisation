"""Quantile calibration, marginal distributions and proper-score diagnostics."""

import numpy as np


def quantile_grid(levels: list[float]) -> np.ndarray:
    tau = np.asarray(levels, dtype=float)
    if (tau.ndim != 1 or len(tau) < 3 or not np.isfinite(tau).all()
            or not (np.diff(tau) > 0).all() or tau[0] <= 0 or tau[-1] >= 1 or 0.5 not in tau):
        raise ValueError("Quantiles need increasing probability levels strictly inside (0, 1), including 0.5")
    return tau


def rearrange(predictions: np.ndarray, upper: float | None) -> tuple[np.ndarray, int]:
    if predictions.ndim != 2 or not np.isfinite(predictions).all():
        raise ValueError("Quantile predictions must form a finite two-dimensional array")
    crossed = int((np.diff(predictions, axis=1) < 0).any(axis=1).sum())
    ordered = np.sort(predictions, axis=1)
    if upper is not None:
        if not np.isfinite(upper) or upper <= 0:
            raise ValueError("Wind capacity bound must be positive and finite")
        ordered = np.clip(ordered, 0, upper)
    return ordered, crossed


def calibration_offsets(predictions: np.ndarray, observed: np.ndarray, tau: np.ndarray) -> np.ndarray:
    if not len(observed) or predictions.shape != (len(observed), len(tau)) or not np.isfinite(observed).all():
        raise ValueError("Calibration needs matched, finite forecast and outcome rows")
    errors = observed[:, None] - predictions
    return np.asarray([np.quantile(errors[:, index], level, method="inverted_cdf")
                       for index, level in enumerate(tau)])


def strata(predictions: np.ndarray, tau: np.ndarray, members: int) -> np.ndarray:
    """Sample each quantile function at identical mid-stratum probabilities."""
    if members < 2:
        raise ValueError("An ensemble must have at least two members")
    uniform = (np.arange(members) + 0.5) / members
    return np.column_stack([np.interp(uniform, tau, row) for row in predictions])


def cdf_limits(predictions: np.ndarray, tau: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return P(X < y) and P(X <= y) for the interpolated, endpoint-capped CDF."""
    p = np.r_[0, tau, 1]
    low = np.empty(len(value))
    high = np.empty(len(value))
    for i, (row, y) in enumerate(zip(predictions, value, strict=True)):
        knots = np.r_[row[0], row, row[-1]]
        left = np.searchsorted(knots, y, side="left")
        right = np.searchsorted(knots, y, side="right")
        if left != right:
            low[i], high[i] = p[left], p[right - 1]
        else:
            low[i] = high[i] = np.interp(y, knots, p, left=0, right=1)
    return low, high


def marginal_scores(predictions: np.ndarray, observed: np.ndarray, tau: np.ndarray,
                    events: list[tuple[str, float, str]], seed: int) -> dict:
    delta = observed[:, None] - predictions
    pinball = np.maximum(tau * delta, (tau - 1) * delta)
    reliability = (delta <= 0).mean(axis=0)
    p = np.r_[0, tau, 1]
    loss = np.column_stack((np.maximum(-delta[:, 0], 0), pinball, np.maximum(delta[:, -1], 0)))
    pit_low, pit_high = cdf_limits(predictions, tau, observed)
    pit = pit_low + np.random.default_rng(seed).random(len(observed)) * (pit_high - pit_low)
    report = {"rows": len(observed), "mean_pinball": float(pinball.mean()),
              "crps_grid_approx": float(2 * np.trapezoid(loss, p, axis=1).mean()),
              "pinball_by_quantile": pinball.mean(axis=0).tolist(), "empirical_quantile_frequency": reliability.tolist(),
              "mean_absolute_calibration_error": float(np.abs(reliability - tau).mean()),
              "pit_histogram_10_bins": np.histogram(pit, bins=np.linspace(0, 1, 11))[0].tolist(),
              "intervals": {}, "brier": {}}
    for confidence in (0.5, 0.8, 0.9, 0.98):
        tail = (1 - confidence) / 2
        lower = np.flatnonzero(np.isclose(tau, tail))
        upper = np.flatnonzero(np.isclose(tau, 1 - tail))
        if lower.size and upper.size:
            lo, hi = predictions[:, lower[0]], predictions[:, upper[0]]
            report["intervals"][str(confidence)] = {"coverage": float(((lo <= observed) & (observed <= hi)).mean()),
                                                     "mean_width": float((hi - lo).mean())}
    for name, threshold, direction in events:
        lt, le = cdf_limits(predictions, tau, np.full(len(observed), threshold))
        probability = lt if direction == "below" else 1 - le
        realised = observed < threshold if direction == "below" else observed > threshold
        report["brier"][name] = {"score": float(((probability - realised) ** 2).mean()),
                                 "observed_frequency": float(realised.mean()),
                                 "mean_probability": float(probability.mean())}
    return report
