"""Train the three models on the default fleet and print the tables used in the README."""

from __future__ import annotations

from pump_life_forecaster.evaluate import evaluate_models, planning_inputs, risk_table
from pump_life_forecaster.plan import plan_by_risk, plan_by_vibration
from pump_life_forecaster.report import calibration_table, plan_table, scores_table
from pump_life_forecaster.sim import simulate_fleet
from pump_life_forecaster.train import MODEL_KINDS, train_model

BUDGETS = (1, 2, 3, 4)


def main() -> None:
    fleet = simulate_fleet()
    print(
        f"fleet: {fleet.n_pumps} pumps, {int(fleet.event.sum())} failures observed, "
        f"{int((~fleet.event).sum())} still running ({fleet.censored_fraction:.1%} censored)"
    )
    models = {kind: train_model(kind, fleet) for kind in MODEL_KINDS}
    print()
    print("median-RUL bias against the oracle, concordance and integrated Brier score (test pumps)")
    print(scores_table(evaluate_models(models, fleet)))
    print()
    print("calibration of P(fail <= 8 weeks), hazard model")
    print(calibration_table(risk_table(models["hazard"], fleet)))

    lm, p8 = planning_inputs(models["hazard"], fleet)
    for budget in BUDGETS:
        print()
        print(f"planner, {budget} overhauls a month")
        print(
            plan_table(
                {
                    "hazard risk ranking": plan_by_risk(lm, p8, budget),
                    "vibration threshold": plan_by_vibration(lm, budget),
                }
            )
        )


if __name__ == "__main__":
    main()
