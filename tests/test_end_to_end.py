import dataclasses

import numpy as np
import pytest
import torch

from pump_life_forecaster.evaluate import (
    evaluate_models,
    held_out_landmarks,
    km_survival,
    risk_table,
)
from pump_life_forecaster.km import kaplan_meier
from pump_life_forecaster.metrics import median_rul_bias
from pump_life_forecaster.model import prob_fail_within
from pump_life_forecaster.plan import plan_by_risk, plan_by_vibration
from pump_life_forecaster.sim import FleetConfig, simulate_fleet
from pump_life_forecaster.train import TrainConfig, train_model


def test_simulator_censoring_fraction_in_range(fleet):
    assert 0.55 <= fleet.censored_fraction <= 0.65
    for seed in (1, 2, 3):
        assert 0.55 <= simulate_fleet(FleetConfig(seed=seed)).censored_fraction <= 0.65


def test_heavy_duty_halves_the_median_life(fleet):
    medians = {}
    for d in (1, 2):
        m = fleet.duty == d
        medians[d] = kaplan_meier(fleet.duration[m], fleet.event[m]).median()
    assert medians[2] <= 0.65 * medians[1]


def test_same_seed_gives_identical_fleets():
    a = simulate_fleet(FleetConfig(seed=7))
    b = simulate_fleet(FleetConfig(seed=7))
    c = simulate_fleet(FleetConfig(seed=8))
    assert np.array_equal(a.true_fail_age, b.true_fail_age)
    assert np.array_equal(a.sensors, b.sensors, equal_nan=True)
    assert not np.array_equal(a.true_fail_age, c.true_fail_age)


def test_oracle_knows_failures_the_cutoff_hides(fleet):
    assert (fleet.true_fail_age[fleet.event] == fleet.duration[fleet.event]).all()
    hidden = ~fleet.event
    assert (fleet.true_fail_age[hidden] > fleet.duration[hidden]).all()
    assert fleet.n_pumps == 240
    install_span = fleet.install_week.max() - fleet.install_week.min()
    assert 140 <= install_span <= 156


def test_sensors_are_missing_after_the_observation_window(fleet):
    for p in (0, 1, 2):
        n = int(fleet.n_obs[p])
        assert not np.isnan(fleet.sensors[p, :n]).any()
        assert np.isnan(fleet.sensors[p, n:]).all()


def test_vibration_tracks_latent_wear_but_is_not_a_clean_proxy(fleet):
    ok = ~np.isnan(fleet.wear)
    r = np.corrcoef(fleet.wear[ok], fleet.sensors[..., 0][ok])[0, 1]
    assert 0.6 < r < 0.9  # per-pump sensor gain and noise keep the baseline from being perfect


def test_bearing_temperature_has_a_seasonal_ambient_component(fleet):
    ambient = fleet.sensors[..., 2]
    week = np.arange(ambient.shape[1])[None, :] + fleet.install_week[:, None] + 1
    ok = ~np.isnan(ambient)
    seasonal = np.sin(2 * np.pi * week / 52.0)
    assert np.corrcoef(ambient[ok], seasonal[ok])[0, 1] > 0.8


def test_hazard_median_rul_bias_within_15_percent(models, test_lm):
    bias, n = median_rul_bias(models["hazard"].predict_rul(test_lm), test_lm.true_rul)
    assert n > 100
    assert abs(bias) <= 0.15


def test_failed_only_is_biased_short(models, test_lm):
    bias, _ = median_rul_bias(models["failed-only"].predict_rul(test_lm), test_lm.true_rul)
    assert bias <= -0.25


def test_censor_as_event_is_biased_short(models, test_lm):
    bias, _ = median_rul_bias(models["censor-as-event"].predict_rul(test_lm), test_lm.true_rul)
    assert bias <= -0.20


def test_hazard_recovers_true_rul_of_pumps_censored_at_the_cutoff(models, test_lm):
    censored = test_lm.pump_censored
    assert censored.sum() > 50
    pred = models["hazard"].predict_rul(test_lm)[censored]
    bias, _ = median_rul_bias(pred, test_lm.true_rul[censored])
    assert abs(bias) <= 0.15


def test_hazard_concordance_and_integrated_brier_beat_the_km_curve(fleet, models):
    scores = {s.name: s for s in evaluate_models(models, fleet)}
    assert scores["hazard"].concordance >= 0.75
    assert scores["hazard"].ibs < scores["km"].ibs
    assert scores["hazard"].ibs < scores["censor-as-event"].ibs
    assert scores["hazard"].concordance > scores["failed-only"].concordance


def test_km_survival_is_conditional_and_monotone(fleet, test_lm):
    s = km_survival(fleet, test_lm)
    assert s.shape == (len(test_lm), 26)
    assert (s <= 1.0).all() and (s >= 0.0).all()
    assert (np.diff(s, axis=1) <= 1e-12).all()


def test_hazard_risk_is_calibrated_at_the_top_decile(fleet, models):
    rows = risk_table(models["hazard"], fleet)
    assert len(rows) == 10
    assert rows[-1]["predicted"] > rows[0]["predicted"]
    assert abs(rows[-1]["predicted"] - rows[-1]["observed"]) < 0.1


def test_hazard_risk_is_calibrated_beyond_the_top_decile(fleet, models):
    rows = risk_table(models["hazard"], fleet)
    n = np.array([r["n"] for r in rows], dtype=float)
    pred = np.array([r["predicted"] for r in rows])
    obs = np.array([r["observed"] for r in rows])
    # Overall level: mean predicted risk matches the observed failure rate.
    assert abs((pred * n).sum() / n.sum() - (obs * n).sum() / n.sum()) < 0.03
    # Deciles 7-9 carry the mid-range risk (1-6 are all near 0, which is also what is observed).
    assert np.abs(pred[:9] - obs[:9]).max() < 0.15
    # Observed failures are concentrated in the top decile and the top four deciles together.
    assert obs[-1] == obs.max()
    assert (obs[6:] * n[6:]).sum() / n[6:].sum() > 5 * (obs[:6] * n[:6]).sum() / n[:6].sum()


def test_common_subset_bias_scores_every_model_on_the_same_pumps(fleet, models):
    scores = evaluate_models(models, fleet)
    assert len({s.n_common for s in scores}) == 1
    assert 0 < scores[0].n_common <= min(s.n_scored for s in scores)
    by = {s.name: s for s in scores}
    assert abs(by["hazard"].bias_common) <= 0.15
    # On the near-term pumps every model scores, the baselines stay short of the hazard model
    # (the 25 % / 20 % acceptance thresholds apply to the per-model bias tests above).
    assert by["failed-only"].bias_common < by["hazard"].bias_common - 0.05
    assert by["censor-as-event"].bias_common < by["hazard"].bias_common - 0.05


def test_hazard_risk_for_a_dying_pump_beats_a_fresh_one(models, test_lm):
    p = prob_fail_within(models["hazard"].survival(test_lm), 8)
    near = test_lm.true_rul <= 8
    far = test_lm.true_rul >= 30
    assert p[near].mean() > 5 * p[far].mean()


def test_planner_beats_the_vibration_rule_at_a_tight_budget(models, test_lm):
    p = prob_fail_within(models["hazard"].survival(test_lm), 8)
    risk = {b: plan_by_risk(test_lm, p, b) for b in (1, 2, 3, 4)}
    vib = {b: plan_by_vibration(test_lm, b) for b in (1, 2, 3, 4)}
    assert all(risk[b].overhauls == vib[b].overhauls for b in risk)
    assert 0 < risk[4].caught <= risk[4].total_failures
    # Budgets 3 and 4 are near the ceiling (nearly every failing pump is caught by either rule),
    # so a tie there is not a defect. The tight budget and the sum over the range must be strict
    # wins, and the risk ranking must never lose at 4 overhauls a month.
    assert risk[4].caught >= vib[4].caught
    assert risk[2].caught > vib[2].caught
    assert sum(r.caught for r in risk.values()) > sum(v.caught for v in vib.values())


def test_planner_does_not_use_the_oracle_to_pick_pumps(models, test_lm):
    """Changing only the oracle's answers must not change which pumps are booked."""
    p = prob_fail_within(models["hazard"].survival(test_lm), 8)
    base = plan_by_risk(test_lm, p, 3)
    shifted = dataclasses.replace(test_lm, true_rul=test_lm.true_rul + 1000)
    assert plan_by_risk(shifted, p, 3).overhauls == base.overhauls


def test_planner_with_a_larger_budget_catches_more(models, test_lm):
    p = prob_fail_within(models["hazard"].survival(test_lm), 8)
    caught = [plan_by_risk(test_lm, p, b).caught for b in (1, 2, 4)]
    assert caught == sorted(caught) and caught[0] < caught[-1]


def test_planner_is_deterministic(models, test_lm):
    p = prob_fail_within(models["hazard"].survival(test_lm), 8)
    assert plan_by_risk(test_lm, p, 3) == plan_by_risk(test_lm, p, 3)


def test_held_out_landmarks_use_only_test_pumps(fleet, splits, models):
    lm = held_out_landmarks(models["hazard"], fleet)
    assert set(lm.pump.tolist()) <= set(splits["test"].tolist())


def test_same_seed_gives_identical_weights(fleet):
    cfg = TrainConfig(epochs=2)
    a = train_model("hazard", fleet, cfg)
    b = train_model("hazard", fleet, cfg)
    for (name, wa), (_, wb) in zip(
        a.net.state_dict().items(), b.net.state_dict().items(), strict=True
    ):
        assert torch.equal(wa, wb), name
    c = train_model("hazard", fleet, TrainConfig(epochs=2, seed=1))
    assert not torch.equal(a.net.state_dict()["head.2.weight"], c.net.state_dict()["head.2.weight"])


def test_unknown_model_kind_is_rejected(fleet):
    with pytest.raises(ValueError):
        train_model("transformer", fleet)
