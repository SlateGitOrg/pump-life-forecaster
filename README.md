# pump-life-forecaster

[![CI](https://github.com/SlateGitOrg/pump-life-forecaster/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/pump-life-forecaster/actions/workflows/ci.yml)

![pump-life-forecaster](assets/hero.png)

Remaining-useful-life forecasts for a fleet of centrifugal pumps, from a GRU that outputs 26 two-week discrete hazards and is trained with a censored likelihood. A seeded simulator keeps every pump's true failure week, including pumps still running at the data cut-off, so the bias of each method is measured against the truth. The data is synthetic.

## The problem

Reliability engineers want a remaining-useful-life estimate for each pump from weekly condition-monitoring data, so overhaul crews can be booked weeks ahead. Most pumps in the record have not failed yet. Training only on failed pumps, or counting "still running at the cut-off" as a failure, makes every estimate too short, and the fleet is overhauled early. The likelihood used here treats a censored pump as evidence of survival instead, and the simulator checks that this removes the bias.

## How it works

```mermaid
flowchart LR
    SIM["Fleet simulator<br/>240 pumps, weekly sensors"] --> OBS["Censored histories<br/>cut-off hides later failures"]
    SIM --> ORA["Hidden oracle<br/>true failure week of every pump"]
    OBS --> HAZ["HazardNet<br/>censored NLL"]
    OBS --> FO["FailedOnly<br/>GRU regressor, failed pumps"]
    OBS --> CE["CensorAsEvent<br/>censoring counted as failure"]
    HAZ --> EV["Evaluation<br/>IPCW Brier, Antolini C, bias"]
    FO --> EV
    CE --> EV
    ORA --> EV
    EV --> PLAN["Planner<br/>rank pumps by P(fail in 8 weeks)"]
```

- `sim`: wear w(t) = rate * t^1.3 plus a random walk, a log-normal rate scaled by duty regime (light 0.7, normal 1.0, heavy 2.2), a per-pump failure threshold. Sensors are vibration RMS (with a log-normal weekly noise of 0.25 and a per-pump sensor gain of 0.35, so it tracks wear with r of about 0.65 instead of being a near-exact proxy), bearing temperature (with seasonal ambient), ambient temperature, efficiency drop and duty. The cut-off is picked so 60 % of pumps are still running.
- `data`: pumps are split by pump, two thirds / one sixth / one sixth (160 / 40 / 40 for the default 240; `simulate --pumps N` scales the split and refuses fewer than 60 pumps). Every pump gets a landmark every 4 weeks of age while it is running and observed, with up to 52 weeks of history, padded and masked.
- `model`: the GRU encoding is joined with static features (duty one-hot, age) and mapped to 26 hazards h_k. S_k = prod_{j<=k}(1 - h_j) is non-increasing by construction. Median RUL and P(fail within h weeks) are read off S.
- `loss`: an event in interval k contributes sum_{j<k} log(1 - h_j) + log h_k; a pump censored after interval k contributes sum_{j<=k} log(1 - h_j).
- `km`: Kaplan-Meier with ties, plus the censoring distribution G used for the IPCW weights.
- `metrics`: Antolini time-dependent concordance, IPCW Brier score, integrated Brier score, median-RUL bias against the oracle, calibration deciles.
- `plan`: each month, book the `n` highest-scoring pumps that were not booked in the previous 8 weeks. A booking is a hit when the oracle says the pump fails within 8 weeks; the oracle only scores the plan, it never changes it.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # CPU torch from PyPI on macOS; on Linux add
                                   # --extra-index-url https://download.pytorch.org/whl/cpu
pytest -q

python scripts/demo.py             # the tables below

pump-life-forecaster simulate
pump-life-forecaster train --model hazard
pump-life-forecaster train --model failed-only
pump-life-forecaster train --model censor-as-event
pump-life-forecaster evaluate
pump-life-forecaster plan --budget 4
```

The CLI keeps its state in `.pump-life/` (`--workdir` changes it).

## Example output

From `python scripts/demo.py` (seed 0, CPU, about 20 s of CPU time). Bias is the median of (predicted - true) / true median RUL, with the truth taken from the oracle; only pumps whose predicted median lies inside the 52-week horizon are scored, which is why the count (`scored`) differs by model. `common bias` is the same statistic on the 118 pumps that every model scores, so the models are compared on identical pumps; on those near-term pumps the gap between the hazard model and the baselines is smaller than in the first column, and the ordering is unchanged. `km` is the population Kaplan-Meier curve conditioned on the pump's age.

```text
fleet: 240 pumps, 96 failures observed, 144 still running (60.0% censored)

median-RUL bias against the oracle, concordance and integrated Brier score (test pumps)
model            median-RUL bias  scored  common bias  concordance     IBS
hazard                     -4.8%     257        +8.4%        0.876   0.085
failed-only               -33.8%     603       -12.7%        0.658   0.132
censor-as-event           -28.9%     406       -22.2%        0.806   0.113
km                        +40.7%     137       +51.8%        0.736   0.129
common bias: the 118 pumps every model scores

calibration of P(fail <= 8 weeks), hazard model
decile     n  predicted  observed
     1    61      0.000     0.000
     2    61      0.000     0.000
     3    61      0.000     0.000
     4    60      0.000     0.000
     5    60      0.001     0.000
     6    60      0.003     0.000
     7    60      0.011     0.033
     8    60      0.043     0.017
     9    60      0.122     0.233
    10    60      0.346     0.317

planner, 1 overhauls a month
rule                   overhauls  caught  of failing  precision
hazard risk ranking           42       8          19      19.0%
vibration threshold           42       8          19      19.0%

planner, 2 overhauls a month
rule                   overhauls  caught  of failing  precision
hazard risk ranking           84      15          19      17.9%
vibration threshold           84      13          19      15.5%

planner, 3 overhauls a month
rule                   overhauls  caught  of failing  precision
hazard risk ranking          123      16          19      13.0%
vibration threshold          123      17          19      13.8%

planner, 4 overhauls a month
rule                   overhauls  caught  of failing  precision
hazard risk ranking          157      19          19      12.1%
vibration threshold          157      19          19      12.1%
```

`HazardNet` is the only model near zero bias. `FailedOnly` and `CensorAsEvent` are about a third short, as the argument predicts. The planner comparison is modest and mixed, and it should be read as such. Over budgets 1 to 4 the risk ranking catches 58 failing-pump slots against 57 for the vibration ranking: it wins at 2 a month (15 against 13 of 19), ties at 1 and 4 (8 and 19), and loses at 3 (16 against 17). Vibration RMS stays a useful signal even with sensor noise and a per-pump gain, and the planner can only catch 19 pumps, so a budget of 4 saturates both rules. The test requires the risk ranking to win at 2, never to lose at 4 and to win on the sum; it does not claim a win at every budget.

## Design decisions

- **Discrete hazards instead of a parametric distribution.** 26 free hazards need no Weibull assumption and make the censored likelihood a few lines; the cost is a 2-week grid and a 52-week horizon, so a median beyond the horizon is capped.
- **Landmark sequences, one per pump per 4 weeks.** This turns a few hundred pumps into about 4,000 training rows, but rows of one pump are correlated, so the split is by pump and the validation set picks the epoch.
- **Evaluation against the oracle, not only against censored data.** IPCW metrics correct for censoring inside the observed data; the oracle bias catches what they cannot. The cost is that the claim holds for the simulator, not for a real fleet.
- **Bias counts only predictions inside the horizon.** A prediction of "more than 52 weeks" has no number to compare, and selecting on the prediction rather than the outcome keeps a calibrated model at zero.
- **Planner rest period, not oracle feedback.** An earlier version removed a booked pump from the pool only when the oracle said the booking was a hit. That is oracle feedback: the policy consumed future information, and because misses were rebooked every month it also saturated, with both rankings catching 18 of 19 failing pumps. A booked pump now rests for 8 weeks by the calendar alone, so the plan depends only on the scores (a test shifts the oracle and checks the bookings do not move). Rebooking after the rest period is still allowed, so a high budget still approaches the ceiling and the comparison is read over a budget sweep, not at one saturated point.
- **Calibration is only informative in the top deciles.** On the test pumps deciles 1 to 6 all have predicted and observed risk of about 0, so the table checks the level of risk only from decile 7 up; the test therefore checks the overall mean risk, deciles 1 to 9 within 0.15 and the concentration of failures in the top four deciles.
- **Landmark rows are treated as independent in the scores.** Concordance and the censoring estimate behind the IPCW weights count every landmark row, although rows of the same pump are correlated, so the figures are descriptive and carry no confidence interval. Pumps that fail beyond the 52-week horizon are encoded as censored at the last interval; that only moves the censoring estimate past the 26-interval grid, so the weights on the grid are unaffected.
- **Determinism over speed.** `torch.use_deterministic_algorithms(True)` and one thread; the same seed gives identical weights, and the whole suite trains each model once.

## Testing

```bash
pytest -q
```

86 tests pass (about 70 s wall time measured on a loaded machine). They cover the Kaplan-Meier and likelihood hand examples, monotone survival over 20 random initialisations, padding invariance, the IPCW Brier score on a hand-computed four-pump case and its equality with the plain Brier score without censoring, concordance, the simulator (censoring fraction, duty effect, seed determinism, oracle), the median-RUL bias thresholds for the three models, the planner (budget sweep, no oracle feedback), calibration beyond the top decile, the common-subset bias, the CLI on a fleet that is not 240 pumps, the scaled split, identical weights for the same seed and the CLI round trip.

## Project layout

```text
src/pump_life_forecaster/
  sim.py       fleet simulator and oracle
  data.py      landmarks, pump-level splits, standardiser, censor-as-event targets
  model.py     HazardNet, RulRegressor, survival / median RUL / risk helpers
  loss.py      censored discrete-time negative log-likelihood
  km.py        Kaplan-Meier and censoring distribution
  train.py     training loops, model save and load
  metrics.py   concordance, IPCW Brier, bias, calibration
  evaluate.py  scoring of the models and the KM curve
  plan.py      maintenance planner and vibration baseline
  report.py    text tables
  cli.py       pump-life-forecaster command
scripts/demo.py
tests/
```

## License

MIT
