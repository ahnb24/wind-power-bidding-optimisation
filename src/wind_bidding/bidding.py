"""Optimise one auction's hourly commitments against GB single-price settlement."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pyomo.environ as pyo


def validate_probabilities(probabilities: np.ndarray) -> None:
    if (probabilities.ndim != 1 or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1, rtol=0, atol=1e-12)):
        raise ValueError("Scenario probabilities must be finite, nonnegative and sum to one")


def validate_risk(alpha: float, risk_weight: float, exposure_cost: float) -> None:
    if not (0 < alpha < 1):
        raise ValueError("CVaR confidence must be strictly between zero and one")
    if not np.isfinite([risk_weight, exposure_cost]).all() or min(risk_weight, exposure_cost) < 0:
        raise ValueError("Risk weight and exposure cost must be finite and nonnegative")


@dataclass(frozen=True)
class AuctionInputs:
    """Scenario by delivery matrices in time order, with two settlement periods per hour."""

    probability: np.ndarray
    wind_mw: np.ndarray
    day_ahead_gbp_mwh: np.ndarray
    imbalance_gbp_mwh: np.ndarray
    capacity_mw: float

    def __post_init__(self) -> None:
        validate_probabilities(self.probability)
        expected = (len(self.probability), 2 * self.hours)
        if (not self.hours or self.day_ahead_gbp_mwh.shape != (expected[0], self.hours)
                or self.wind_mw.shape != expected or self.imbalance_gbp_mwh.shape != expected):
            raise ValueError("Require one hourly price and two wind and imbalance observations per product and path")
        if not np.isfinite(self.capacity_mw) or self.capacity_mw <= 0:
            raise ValueError("Portfolio capacity must be finite and positive")
        if (not all(np.isfinite(values).all() for values in
                    (self.wind_mw, self.day_ahead_gbp_mwh, self.imbalance_gbp_mwh))
                or (self.wind_mw < 0).any() or (self.wind_mw > self.capacity_mw).any()):
            raise ValueError("Require finite inputs and wind within the portfolio bounds")

    @property
    def hours(self) -> int:
        return self.day_ahead_gbp_mwh.shape[1] if self.day_ahead_gbp_mwh.ndim == 2 else 0

    def mean_path(self) -> "AuctionInputs":
        """Derive all deterministic point inputs from the available scenario marginals."""
        return AuctionInputs(
            np.ones(1), (self.probability @ self.wind_mw)[None, :].clip(0, self.capacity_mw),
            (self.probability @ self.day_ahead_gbp_mwh)[None, :],
            (self.probability @ self.imbalance_gbp_mwh)[None, :], self.capacity_mw,
        )

    def subset(self, indices: np.ndarray) -> "AuctionInputs":
        probability = self.probability[indices]
        mass = probability.sum()
        if mass <= 0:
            raise ValueError("Scenario subset must contain positive probability")
        return AuctionInputs(
            probability / mass, self.wind_mw[indices],
            self.day_ahead_gbp_mwh[indices], self.imbalance_gbp_mwh[indices], self.capacity_mw,
        )


def tail_revenue(revenue: np.ndarray, probability: np.ndarray, alpha: float) -> float:
    """Average the worst 1 - alpha probability mass, including a fractional boundary path."""
    order = np.argsort(revenue, kind="stable")
    tail_mass = 1 - alpha
    cumulative = np.r_[0.0, np.cumsum(probability[order])]
    weights = np.diff(np.minimum(cumulative, tail_mass)) / tail_mass
    return float(weights @ revenue[order])


@dataclass(frozen=True)
class BidScore:
    expected_market_revenue_gbp: float
    expected_revenue_gbp: float
    cvar_loss_gbp: float
    lower_tail_revenue_gbp: float
    expected_absolute_imbalance_mwh: float


def score_bid(inputs: AuctionInputs, bid: np.ndarray, alpha: float, exposure_cost: float = 0) -> BidScore:
    """Recompute revenue and risk from the actual MW decisions independently of Pyomo."""
    validate_risk(alpha, 0, exposure_cost)
    if (bid.shape != (inputs.hours,) or not np.isfinite(bid).all()
            or (bid < 0).any() or (bid > inputs.capacity_mw).any()):
        raise ValueError("Require one finite commitment within capacity for every hourly product")
    imbalance = 0.5 * (inputs.wind_mw - bid.repeat(2))
    absolute = np.abs(imbalance).sum(axis=1)
    market = inputs.day_ahead_gbp_mwh @ bid + (imbalance * inputs.imbalance_gbp_mwh).sum(axis=1)
    revenue = market - exposure_cost * absolute
    tail = tail_revenue(revenue, inputs.probability, alpha)
    return BidScore(float(inputs.probability @ market), float(inputs.probability @ revenue),
                    -tail, tail, float(inputs.probability @ absolute))


@dataclass(frozen=True)
class BidSolution:
    committed_mw: np.ndarray
    score: BidScore
    solver_status: str
    termination: str
    objective_gbp: float
    solver_runtime_seconds: float
    variables: int
    constraints: int
    max_bound_violation_mw: float
    max_constraint_violation: float


def optimise_bids(
    inputs: AuctionInputs, *, alpha: float = 0.95, risk_weight: float = 0, exposure_cost: float = 0,
) -> BidSolution:
    """Solve the deterministic, risk-neutral or mean-CVaR LP with one shared bid vector."""
    validate_risk(alpha, risk_weight, exposure_cost)
    # Paths of zero probability do not affect either the expectation or the tail.
    positive = np.flatnonzero(inputs.probability > 0)
    paths = inputs.subset(positive)
    model = pyo.ConcreteModel()
    model.hours = pyo.RangeSet(0, paths.hours - 1)
    model.paths = pyo.RangeSet(0, len(positive) - 1)
    model.bid = pyo.Var(model.hours, bounds=(0, paths.capacity_mw), initialize=0)
    # Eliminate the signed imbalance equality from revenue using half-hour energy.
    constant = 0.5 * (paths.wind_mw * paths.imbalance_gbp_mwh).sum(axis=1)
    spread = paths.day_ahead_gbp_mwh - 0.5 * (paths.imbalance_gbp_mwh[:, ::2]
                                             + paths.imbalance_gbp_mwh[:, 1::2])
    if exposure_cost:
        model.periods = pyo.RangeSet(0, 2 * paths.hours - 1)
        model.absolute = pyo.Var(model.paths, model.periods, domain=pyo.NonNegativeReals)

        @model.Expression(model.paths, model.periods)
        def imbalance(m, s, t):
            return 0.5 * (paths.wind_mw[s, t] - m.bid[t // 2])

        @model.Constraint(model.paths, model.periods)
        def surplus(m, s, t):
            return m.absolute[s, t] >= m.imbalance[s, t]

        @model.Constraint(model.paths, model.periods)
        def shortfall(m, s, t):
            return m.absolute[s, t] >= -m.imbalance[s, t]

    @model.Expression(model.paths)
    def revenue(m, s):
        cost = exposure_cost * sum(m.absolute[s, t] for t in m.periods) if exposure_cost else 0
        return constant[s] + sum(float(spread[s, h]) * m.bid[h] for h in m.hours) - cost

    objective = sum(float(paths.probability[s]) * model.revenue[s] for s in model.paths)
    if risk_weight:
        model.threshold = pyo.Var(domain=pyo.Reals)
        model.excess = pyo.Var(model.paths, domain=pyo.NonNegativeReals)

        @model.Constraint(model.paths)
        def loss_excess(m, s):
            return m.excess[s] >= -m.revenue[s] - m.threshold

        cvar_loss = model.threshold + sum(
            float(paths.probability[s]) * model.excess[s] for s in model.paths
        ) / (1 - alpha)
        objective -= risk_weight * cvar_loss

    model.objective = pyo.Objective(expr=objective, sense=pyo.maximize)
    solver = pyo.SolverFactory("appsi_highs")
    solver.options["threads"] = 1
    started = perf_counter()
    result = solver.solve(model, load_solutions=False)
    elapsed = perf_counter() - started
    pyo.assert_optimal_termination(result)
    model.solutions.load_from(result)

    raw = np.array([pyo.value(model.bid[h]) for h in model.hours])
    bid = raw.clip(0, paths.capacity_mw)
    bound_error = float(np.max(np.abs(raw - bid)))
    constraints = list(model.component_data_objects(pyo.Constraint, active=True))
    constraint_error = max((max(0.0, pyo.value(c.body) - pyo.value(c.upper)) for c in constraints), default=0.0)
    score = score_bid(inputs, bid, alpha, exposure_cost)
    value = pyo.value(model.objective)
    recomputed = score.expected_revenue_gbp - risk_weight * score.cvar_loss_gbp
    if max(bound_error, constraint_error) > 1e-6 or not np.isclose(value, recomputed, rtol=1e-9, atol=1e-5):
        raise ValueError("HiGHS result failed the primal feasibility or independent objective check")
    variables = sum(1 for _ in model.component_data_objects(pyo.Var, active=True))
    return BidSolution(bid, score, str(result.solver.status), str(result.solver.termination_condition),
                       float(value), elapsed, variables, len(constraints), bound_error, constraint_error)
