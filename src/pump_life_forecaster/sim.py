"""Seeded pump-fleet simulator with a hidden failure-time oracle.

Every pump wears along w(t) = rate * t**1.3 + random walk and fails the first week the wear
crosses its own threshold. The sensors the models see are noisy functions of the wear. An
administrative cut-off date hides the failures that have not happened yet, but the simulator
keeps every pump's true failure week (``Fleet.true_fail_age``) so the methods can be scored
against the truth instead of against censored data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURES = ("vibration_rms", "bearing_temp", "ambient_temp", "efficiency_drop", "duty")
DUTY_NAMES = ("light", "normal", "heavy")


@dataclass(frozen=True)
class FleetConfig:
    n_pumps: int = 240
    install_span: int = 156  # pumps are installed over three years of weeks
    max_age: int = 600  # weeks simulated per pump
    target_censoring: float = 0.60  # share of pumps still running at the cut-off
    cutoff_week: int | None = None  # calendar week of the cut-off; None picks it from the target
    base_rate: float = 2.5e-3
    rate_sigma: float = 0.25  # log-normal spread of the latent wear rate
    duty_probs: tuple[float, float, float] = (0.3, 0.5, 0.2)
    duty_mult: tuple[float, float, float] = (0.7, 1.0, 2.2)
    wear_exponent: float = 1.3
    walk_sigma: float = 0.004
    threshold_sigma: float = 0.25
    vibration_noise: float = 0.25  # weekly log-normal noise on the vibration reading
    vibration_bias_sigma: float = 0.35  # per-pump log-normal gain of the vibration sensor
    seed: int = 0


@dataclass(frozen=True)
class Fleet:
    """Observed histories plus the oracle. Models must only read the observed fields."""

    config: FleetConfig
    install_week: np.ndarray  # (n,) calendar week of installation
    duty: np.ndarray  # (n,) 0 light, 1 normal, 2 heavy
    cutoff_week: int
    sensors: np.ndarray  # (n, max_obs, 5) weekly readings, NaN once the pump is gone
    n_obs: np.ndarray  # (n,) weeks of readings per pump
    duration: np.ndarray  # (n,) observed age at failure, or at the cut-off if still running
    event: np.ndarray  # (n,) True when the failure was observed
    true_fail_age: np.ndarray  # oracle: age in weeks at which the pump fails, censored or not
    wear: np.ndarray  # oracle: latent wear, (n, max_obs)

    @property
    def n_pumps(self) -> int:
        return int(self.install_week.shape[0])

    @property
    def censored_fraction(self) -> float:
        return float(1.0 - self.event.mean())


def simulate_fleet(config: FleetConfig | None = None) -> Fleet:
    cfg = config or FleetConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_pumps
    install = rng.integers(0, cfg.install_span, size=n)
    duty = rng.choice(3, size=n, p=np.asarray(cfg.duty_probs))
    rate = (
        cfg.base_rate
        * np.asarray(cfg.duty_mult)[duty]
        * np.exp(rng.normal(0.0, cfg.rate_sigma, size=n))
    )
    threshold = np.exp(rng.normal(0.0, cfg.threshold_sigma, size=n))

    age = np.arange(1, cfg.max_age + 1)
    walk = np.cumsum(rng.normal(0.0, cfg.walk_sigma, size=(n, cfg.max_age)), axis=1)
    wear = rate[:, None] * age[None, :] ** cfg.wear_exponent + walk
    crossed = wear >= threshold[:, None]
    if not crossed.any(axis=1).all():
        raise ValueError("a pump outlived max_age; raise max_age or base_rate")
    fail_age = crossed.argmax(axis=1) + 1

    fail_calendar = install + fail_age
    if cfg.cutoff_week is None:
        cutoff = int(np.quantile(fail_calendar, 1.0 - cfg.target_censoring, method="lower"))
    else:
        cutoff = cfg.cutoff_week
    if cutoff <= install.max():
        raise ValueError("the cut-off falls before the last installation")
    cutoff_age = cutoff - install
    event = fail_age <= cutoff_age
    duration = np.where(event, fail_age, cutoff_age)
    n_obs = np.where(event, fail_age - 1, cutoff_age)

    wear_pos = np.maximum(wear, 0.0)
    calendar = install[:, None] + age[None, :]
    ambient = 16.0 + 9.0 * np.sin(2.0 * np.pi * calendar / 52.0)
    ambient = ambient + rng.normal(0.0, 1.0, size=wear.shape)
    vibration = (0.9 + 3.2 * wear_pos + 0.25 * duty[:, None]) * np.exp(
        rng.normal(0.0, cfg.vibration_noise, size=wear.shape)
    )
    bearing = (
        ambient + 14.0 + 3.0 * duty[:, None] + 16.0 * wear_pos
        + rng.normal(0.0, 1.2, size=wear.shape)
    )  # fmt: skip
    efficiency = np.maximum(7.0 * wear_pos + rng.normal(0.0, 0.35, size=wear.shape), 0.0)
    vibration = vibration * np.exp(rng.normal(0.0, cfg.vibration_bias_sigma, size=n))[:, None]
    duty_col = np.broadcast_to(duty[:, None].astype(float), wear.shape)

    max_obs = int(n_obs.max())
    sensors = np.stack([vibration, bearing, ambient, efficiency, duty_col], axis=2)[:, :max_obs]
    wear_obs = wear_pos[:, :max_obs].copy()
    gone = np.arange(max_obs)[None, :] >= n_obs[:, None]
    sensors[gone] = np.nan
    wear_obs[gone] = np.nan
    return Fleet(
        config=cfg,
        install_week=install,
        duty=duty,
        cutoff_week=cutoff,
        sensors=sensors,
        n_obs=n_obs,
        duration=duration,
        event=event,
        true_fail_age=fail_age,
        wear=wear_obs,
    )
