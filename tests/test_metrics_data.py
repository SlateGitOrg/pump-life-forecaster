import numpy as np
import pytest

from pump_life_forecaster.data import (
    build_landmarks,
    censor_as_event,
    encode_interval,
    split_pumps,
)
from pump_life_forecaster.km import kaplan_meier
from pump_life_forecaster.metrics import (
    calibration_deciles,
    concordance_td,
    integrated_brier,
    interval_censoring_distribution,
    ipcw_brier,
    median_rul_bias,
)


def test_ipcw_brier_hand_computed_four_pump_example():
    # horizon 2; G(1) = 0.9, G(2) = 0.8
    interval = [1, 3, 2, 4]
    event = [True, True, False, False]
    survival = np.array([[0.5, 0.2, 0.1], [0.9, 0.7, 0.5], [0.95, 0.9, 0.8], [0.8, 0.6, 0.5]])
    value = ipcw_brier(survival, interval, event, horizon=2, g=lambda t: 1.0 - 0.1 * np.asarray(t))
    # failed by 2: 0.2^2 / 0.9 ; alive at 2: (0.3^2 + 0.1^2 + 0.4^2) / 0.8
    expected = (0.04 / 0.9 + 0.09 / 0.8 + 0.01 / 0.8 + 0.16 / 0.8) / 4
    assert value == pytest.approx(expected, abs=1e-9)
    assert value == pytest.approx(0.0923611, abs=1e-6)


def test_ipcw_brier_equals_plain_brier_without_censoring():
    rng = np.random.default_rng(3)
    n, k = 30, 8
    survival = np.sort(rng.uniform(0.0, 1.0, size=(n, k)), axis=1)[:, ::-1]
    interval = rng.integers(1, k + 3, size=n)
    event = np.ones(n, dtype=bool)
    g = interval_censoring_distribution(interval, event)
    for h in (2, 5, 8):
        plain = np.mean(((interval <= h).astype(float) - (1.0 - survival[:, h - 1])) ** 2)
        assert ipcw_brier(survival, interval, event, h, g) == pytest.approx(plain)


def test_median_rul_bias_subset_restricts_the_scored_pumps():
    bias, n = median_rul_bias([10.0, 20.0, 30.0], [8.0, 25.0, 30.0], subset=[True, True, False])
    assert n == 2
    assert bias == pytest.approx(np.median([(10 - 8) / 8, (20 - 25) / 25]))


def test_pumps_failing_beyond_the_horizon_only_move_g_past_the_grid():
    # Interval 26 with event False covers both true censorings and failures after 52 weeks.
    interval = np.array([2, 5, 9, 9, 26, 26, 26, 26])
    event = np.array([True, False, False, True, True, False, False, False])
    g = interval_censoring_distribution(interval, event)
    # Their censoring step sits at 26.5, so G is unchanged on every grid point 1..26 ...
    without_step = kaplan_meier(np.where(event, interval, interval + 0.5), ~event & (interval < 26))
    for t in range(1, 27):
        assert float(g(float(t))) == pytest.approx(float(without_step(float(t))))
    # ... and only drops after the last grid point.
    assert float(g(26.5)) < float(g(26.0))


def test_ipcw_upweights_failures_when_censoring_is_heavy():
    interval = np.array([1, 3, 3, 3])
    event = np.array([True, False, False, False])
    survival = np.full((4, 3), 0.5)
    g = interval_censoring_distribution(interval, event)
    assert float(g(1.0)) == 1.0
    assert ipcw_brier(survival, interval, event, 1, g) == pytest.approx(0.25)


def test_concordance_is_one_for_perfect_ordering():
    k = np.array([1, 2, 3, 4, 5])
    rates = 1.0 / k  # earlier failures have the higher hazard
    survival = np.exp(-rates[:, None] * np.arange(1, 8)[None, :] * 3.0)
    assert concordance_td(survival, k, np.ones(5, dtype=bool)) == 1.0


def test_concordance_is_zero_for_reversed_ordering_and_half_for_ties():
    k = np.array([1, 2, 3])
    ev = np.ones(3, dtype=bool)
    survival = np.exp(-np.outer(k, np.arange(1, 5)) * 0.3)
    assert concordance_td(survival, k, ev) == 0.0
    assert concordance_td(np.full((3, 4), 0.5), k, ev) == 0.5


def test_concordance_uses_censored_pumps_only_as_survivors():
    k = np.array([2, 5])
    ev = np.array([True, False])
    survival = np.array([[0.9, 0.3, 0.1], [0.99, 0.9, 0.8]])
    assert concordance_td(survival, k, ev) == 1.0
    with pytest.raises(ValueError):
        concordance_td(survival, np.array([5, 2]), np.array([False, False]))


def test_integrated_brier_of_a_perfect_certain_model_is_small_and_bad_one_is_large():
    k = np.array([2, 4, 6, 8])
    ev = np.ones(4, dtype=bool)
    horizons = np.arange(1, 9)[None, :]
    good = (horizons < k[:, None]).astype(float)
    bad = 1.0 - good
    assert integrated_brier(good, k, ev) == pytest.approx(0.0, abs=1e-12)
    assert integrated_brier(bad, k, ev) > 0.9


def test_median_rul_bias_scores_only_predictions_inside_the_horizon():
    bias, n = median_rul_bias([10.0, 20.0, 60.0], [8.0, 25.0, 50.0], horizon_weeks=52.0)
    assert n == 2
    assert bias == pytest.approx((0.25 + (-0.2)) / 2)
    with pytest.raises(ValueError):
        median_rul_bias([60.0], [10.0])


def test_calibration_deciles_hand_example():
    p = np.linspace(0.05, 0.95, 10)
    y = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
    rows = calibration_deciles(p, y, n_bins=5)
    assert [r["n"] for r in rows] == [2] * 5
    assert rows[0]["predicted"] == pytest.approx(0.10)
    assert [r["observed"] for r in rows] == [0.0, 0.0, 0.5, 1.0, 1.0]


def test_encode_interval_maps_failures_up_and_censoring_down():
    interval, event = encode_interval(np.array([1, 2, 3, 10, 60]), np.array([True] * 5))
    assert interval.tolist() == [1, 1, 2, 5, 26]
    assert event.tolist() == [True, True, True, True, False]
    interval, event = encode_interval(np.array([1, 2, 3, 100]), np.array([False] * 4))
    assert interval.tolist() == [0, 1, 1, 26]
    assert not event.any()


def test_split_is_by_pump_and_disjoint():
    s = split_pumps(240)
    assert [len(s[k]) for k in ("train", "val", "test")] == [160, 40, 40]
    union = np.concatenate([s["train"], s["val"], s["test"]])
    assert len(set(union.tolist())) == 240
    with pytest.raises(ValueError):
        split_pumps(100, sizes=(60, 20, 10))


@pytest.mark.parametrize("n", [60, 100, 240, 500])
def test_default_split_scales_with_the_fleet(n):
    s = split_pumps(n)
    sizes = [len(s[k]) for k in ("train", "val", "test")]
    assert sum(sizes) == n and min(sizes) >= n // 8
    assert len(set(np.concatenate(list(s.values())).tolist())) == n


def test_landmarks_do_not_leak_across_splits_or_into_the_future(fleet, splits, models):
    std = models["hazard"].standardizer
    train = build_landmarks(fleet, splits["train"], std)
    test = build_landmarks(fleet, splits["test"], std)
    assert not set(train.pump.tolist()) & set(test.pump.tolist())
    assert (test.age % 4 == 0).all()
    assert (test.length <= 52).all() and (test.length == np.minimum(test.age, 52)).all()
    # the sequence ends with the reading from the week before the landmark, not later ones
    i = 0
    p, a = int(test.pump[i]), int(test.age[i])
    last = std(fleet.sensors[p, a - 1])
    assert np.allclose(test.seq[i, test.length[i] - 1], last, atol=1e-5)
    assert (test.seq[i, test.length[i] :] == 0).all()


def test_landmark_volume_is_close_to_the_brief(fleet, splits, models):
    std = models["hazard"].standardizer
    total = sum(len(build_landmarks(fleet, splits[k], std)) for k in splits)
    assert 3000 <= total <= 4500


def test_censor_as_event_turns_survivors_into_failures(test_lm):
    interval, event = censor_as_event(test_lm)
    assert event[test_lm.duration <= 52].all()
    survivors = test_lm.pump_censored & (test_lm.duration < 52)
    assert survivors.any()
    assert not test_lm.event[survivors].any()
    assert (interval >= 1).all()
