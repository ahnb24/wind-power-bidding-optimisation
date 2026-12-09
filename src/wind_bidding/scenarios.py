"""Join auction-day forecast marginals with an empirical residual copula."""

import numpy as np

from .probabilistic import strata

WIND = "wind_mw"
DAY_AHEAD = "day_ahead_gbp_mwh"
IMBALANCE = "imbalance_gbp_mwh"
TARGETS = (WIND, DAY_AHEAD, IMBALANCE)
METHODS = ("independent", "temporal", "joint")


def residual_copula(marginals: dict[str, np.ndarray], templates: dict[str, np.ndarray], tau: np.ndarray,
                    members: int, rng: np.random.Generator) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
    periods = len(marginals[WIND])
    rows = len(templates[WIND])
    if periods not in (46, 48, 50) or not rows:
        raise ValueError("Need a valid half-hour auction horizon and historical templates")
    result = {method: {} for method in METHODS}
    selected = rng.integers(rows, size=members)
    for name in TARGETS:
        width = periods // 2 if name == DAY_AHEAD else periods
        if (marginals[name].shape != (width, len(tau)) or templates[name].shape != (rows, width)
                or not np.isfinite(templates[name]).all()):
            raise ValueError(f"Mismatched or non-finite marginals and templates for {name}")
        sorted_draws = strata(marginals[name], tau, members)
        historical = templates[name][selected]
        ranks = np.lexsort((rng.random(historical.shape), historical), axis=0)
        joint = np.empty_like(sorted_draws)
        np.put_along_axis(joint, ranks, sorted_draws, axis=0)
        result["joint"][name] = joint
        # Whole-path permutations retain within-series ranks and disrupt between-series pairing.
        result["temporal"][name] = joint[rng.permutation(members)]
        order = np.argsort(rng.random(joint.shape), axis=0)
        result["independent"][name] = np.take_along_axis(sorted_draws, order, axis=0)
        for ensemble in result.values():
            np.testing.assert_array_equal(np.sort(ensemble[name], axis=0), sorted_draws)
    return result, selected


def dependence_pairs(paths: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    wind, day_ahead, imbalance = (paths[name] for name in TARGETS)
    hourly_as_half_hours = np.repeat(day_ahead, 2, axis=1)
    return {"wind_lag_30m": (wind[:, :-1], wind[:, 1:]),
            "day_ahead_lag_60m": (day_ahead[:, :-1], day_ahead[:, 1:]),
            "imbalance_lag_30m": (imbalance[:, :-1], imbalance[:, 1:]),
            "wind_and_day_ahead": (wind, hourly_as_half_hours),
            "wind_and_imbalance": (wind, imbalance),
            "day_ahead_and_imbalance": (hourly_as_half_hours, imbalance)}


def day_scores(paths: dict[str, np.ndarray], observed: dict[str, np.ndarray], scales: dict[str, float]) -> dict:
    from scipy.spatial.distance import pdist

    normalised = {name: paths[name] / scales[name] for name in TARGETS}
    actual = {name: observed[name][None, :] / scales[name] for name in TARGETS}
    x = np.column_stack([normalised[name] / np.sqrt(len(observed[name])) for name in TARGETS])
    y = np.column_stack([actual[name] / np.sqrt(len(observed[name])) for name in TARGETS])[0]
    energy = np.linalg.norm(x - y, axis=1).mean() - pdist(x).sum() / len(x) ** 2
    sample_pairs = dependence_pairs(normalised)
    actual_pairs = dependence_pairs(actual)
    scores = {}
    for key, (left, right) in sample_pairs.items():
        real_left, real_right = actual_pairs[key]
        delta = np.sqrt(np.abs(left - right)).mean(axis=0) - np.sqrt(np.abs(real_left - real_right))[0]
        scores[key] = float((delta ** 2).mean())
    temporal = np.mean([score for key, score in scores.items() if "_lag_" in key])
    cross = np.mean([score for key, score in scores.items() if "_and_" in key])
    return {"energy": float(energy), "variogram": float((temporal + cross) / 2),
            "temporal_variogram": float(temporal), "cross_variable_variogram": float(cross)}
