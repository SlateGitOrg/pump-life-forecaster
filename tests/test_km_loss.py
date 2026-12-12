import numpy as np
import pytest
import torch

from pump_life_forecaster.km import censoring_distribution, kaplan_meier
from pump_life_forecaster.loss import censored_nll
from pump_life_forecaster.model import (
    HazardNet,
    median_rul,
    prob_fail_within,
    step_survival,
    survival_from_hazards,
)

TIMES = [2, 3, 4, 4, 5, 7, 8, 9]
EVENTS = [1, 0, 1, 1, 0, 1, 0, 1]


def test_kaplan_meier_hand_example():
    km = kaplan_meier(TIMES, EVENTS)
    assert km(2) == pytest.approx(0.875, abs=1e-4)
    assert km(4) == pytest.approx(0.5833, abs=1e-4)
    assert km(7) == pytest.approx(0.3889, abs=1e-4)
    assert km(9) == pytest.approx(0.0, abs=1e-4)


def test_kaplan_meier_is_right_continuous_step_function():
    km = kaplan_meier(TIMES, EVENTS)
    assert km(1.9) == 1.0
    assert km(3.9) == pytest.approx(0.875)
    assert km(100) == 0.0


def test_kaplan_meier_median_and_never_reached():
    assert kaplan_meier(TIMES, EVENTS).median() == 7.0
    assert kaplan_meier([1, 2, 3, 4], [1, 0, 0, 0]).median() == float("inf")


def test_kaplan_meier_counts_tied_censoring_as_at_risk():
    km = kaplan_meier([5, 5], [1, 0])
    assert km(5) == pytest.approx(0.5)


def test_kaplan_meier_rejects_bad_shapes():
    with pytest.raises(ValueError):
        kaplan_meier([1, 2], [1])


def test_censoring_distribution_swaps_roles():
    g = censoring_distribution(TIMES, EVENTS)
    # censorings at 3, 5, 8: at 3 seven are at risk, at 5 four, at 8 two
    assert g(3) == pytest.approx(6 / 7)
    assert g(5) == pytest.approx(6 / 7 * 3 / 4)
    assert g(8) == pytest.approx(6 / 7 * 3 / 4 * 1 / 2)


def test_nll_event_in_interval_two():
    h = torch.tensor([[0.1, 0.2, 0.5]])
    nll = censored_nll(h, torch.tensor([2]), torch.tensor([True]))
    assert float(nll) == pytest.approx(1.71480, abs=1e-5)


def test_nll_censored_after_interval_two():
    h = torch.tensor([[0.1, 0.2, 0.5]])
    nll = censored_nll(h, torch.tensor([2]), torch.tensor([False]))
    assert float(nll) == pytest.approx(0.32850, abs=1e-5)


def test_nll_censored_at_zero_costs_nothing_and_reductions_agree():
    h = torch.tensor([[0.1, 0.2, 0.5], [0.1, 0.2, 0.5]])
    k = torch.tensor([0, 2])
    e = torch.tensor([False, False])
    per = censored_nll(h, k, e, reduction="none")
    assert float(per[0]) == 0.0
    assert float(censored_nll(h, k, e, reduction="sum")) == pytest.approx(float(per.sum()))
    assert float(censored_nll(h, k, e)) == pytest.approx(float(per.mean()))


def test_nll_censoring_is_evidence_of_survival():
    """Treating a censored pump as failing in the same interval costs more than censoring it."""
    h = torch.tensor([[0.05, 0.05, 0.05]])
    k = torch.tensor([3])
    assert float(censored_nll(h, k, torch.tensor([True]))) > float(
        censored_nll(h, k, torch.tensor([False]))
    )


@pytest.mark.parametrize("seed", range(20))
def test_survival_is_monotone_and_bounded(seed):
    torch.manual_seed(seed)
    net = HazardNet(hidden=8)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=2.0)
    seq = torch.randn(6, 52, 5) * 3
    length = torch.randint(1, 53, (6,))
    s = net.survival(seq, length, torch.randn(6, 4))
    assert s.shape == (6, 26)
    assert bool((s <= 1.0).all()) and bool((s >= 0.0).all())
    assert bool((s[:, 1:] <= s[:, :-1] + 1e-7).all())


def test_padding_does_not_change_the_prediction():
    torch.manual_seed(1)
    net = HazardNet(hidden=8).eval()
    seq = torch.randn(3, 52, 5)
    length = torch.tensor([10, 30, 52])
    static = torch.randn(3, 4)
    base = net(seq, length, static)
    scrambled = seq.clone()
    scrambled[0, 10:] = 99.0
    scrambled[1, 30:] = -50.0
    assert torch.allclose(base, net(scrambled, length, static), atol=1e-6)


def test_survival_from_hazards_is_cumulative_product():
    s = survival_from_hazards(torch.tensor([[0.1, 0.2, 0.5]]))
    assert s.tolist()[0] == pytest.approx([0.9, 0.72, 0.36])


def test_median_rul_interpolates_inside_the_crossing_interval():
    s = np.array([[0.8, 0.6, 0.4, 0.2]])
    assert median_rul(s, interval_weeks=2.0)[0] == pytest.approx(5.0)


def test_median_rul_is_capped_at_the_horizon():
    s = np.full((1, 26), 0.9)
    assert median_rul(s)[0] == 52.0


def test_prob_fail_within_interpolates():
    s = np.array([[0.8, 0.6, 0.4]])
    assert prob_fail_within(s, 3.0)[0] == pytest.approx(0.3)
    assert prob_fail_within(s, 0.0)[0] == pytest.approx(0.0)
    assert prob_fail_within(s, 6.0)[0] == pytest.approx(0.6)


def test_step_survival_is_one_until_the_prediction():
    s = step_survival([5.0], n_intervals=4)
    assert s.tolist() == [[1.0, 1.0, 0.0, 0.0]]
