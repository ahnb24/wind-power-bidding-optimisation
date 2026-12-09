"""Hand-solvable tests of single-price settlement and downside risk in HiGHS."""

from math import isclose

import highspy
import pyomo.environ as pyo


def solve_example(risk_weight: float) -> dict:
    model = pyo.ConcreteModel()
    model.scenarios = pyo.Set(initialize=("low", "high"))
    probability = {"low": 0.60, "high": 0.40}
    generation = {"low": (20, 20), "high": (50, 50)}
    imbalance_price = {"low": (20, 20), "high": (80, 80)}
    model.bid = pyo.Var(bounds=(0, 100))

    @model.Expression(model.scenarios)
    def revenue(m, scenario):
        day_ahead_revenue = 50 * m.bid  # One hour at GBP 50/MWh.
        imbalance_revenue = sum(
            0.5 * (output - m.bid) * price
            for output, price in zip(generation[scenario], imbalance_price[scenario], strict=True)
        )
        return day_ahead_revenue + imbalance_revenue

    expected = sum(probability[s] * model.revenue[s] for s in model.scenarios)
    if risk_weight:
        model.threshold = pyo.Var(domain=pyo.Reals)
        model.excess = pyo.Var(model.scenarios, domain=pyo.NonNegativeReals)

        @model.Constraint(model.scenarios)
        def loss_excess(m, scenario):
            return m.excess[scenario] >= -m.revenue[scenario] - m.threshold

        cvar_loss = model.threshold + sum(probability[s] * model.excess[s]
                                         for s in model.scenarios) / 0.10
    else:
        cvar_loss = 0
    model.objective = pyo.Objective(expr=expected - risk_weight * cvar_loss, sense=pyo.maximize)

    solver = pyo.SolverFactory("appsi_highs")
    solver.options["threads"] = 1
    result = solver.solve(model, load_solutions=False)
    pyo.assert_optimal_termination(result)
    model.solutions.load_from(result)
    return {"solver": f"HiGHS {highspy.Highs().version()}",
            "termination": str(result.solver.termination_condition), "bid_mw": pyo.value(model.bid),
            "expected_revenue_gbp": pyo.value(expected),
            "worst_scenario_revenue_gbp": min(pyo.value(model.revenue[s]) for s in model.scenarios),
            "cvar_loss_gbp": pyo.value(cvar_loss) if risk_weight else None}


def optimisation_check() -> dict:
    neutral = solve_example(0)
    risk_aware = solve_example(1)
    for actual, field, expected in (
        (neutral, "bid_mw", 100), (neutral, "expected_revenue_gbp", 2440),
        (neutral, "worst_scenario_revenue_gbp", 1000), (risk_aware, "bid_mw", 60),
        (risk_aware, "expected_revenue_gbp", 2200), (risk_aware, "cvar_loss_gbp", -2200),
    ):
        if not isclose(actual[field], expected, abs_tol=1e-7):
            raise ValueError(f"HiGHS example {field}: expected {expected}, got {actual[field]}")
    return {"risk_neutral": neutral, "cvar_weight_1": risk_aware}
