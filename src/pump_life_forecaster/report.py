"""Plain-text tables shared by the CLI and scripts/demo.py."""

from __future__ import annotations

from .evaluate import Score
from .plan import PlanResult


def scores_table(scores: list[Score]) -> str:
    lines = [
        f"{'model':<16}{'median-RUL bias':>16}{'scored':>8}{'common bias':>13}"
        f"{'concordance':>13}{'IBS':>8}",
    ]
    for s in scores:
        lines.append(
            f"{s.name:<16}{s.bias:>+16.1%}{s.n_scored:>8}{s.bias_common:>+13.1%}"
            f"{s.concordance:>13.3f}{s.ibs:>8.3f}"
        )
    if scores:
        lines.append(f"common bias: the {scores[0].n_common} pumps every model scores")
    return "\n".join(lines)


def calibration_table(rows: list[dict]) -> str:
    lines = [f"{'decile':>6}{'n':>6}{'predicted':>11}{'observed':>10}"]
    for r in rows:
        lines.append(f"{r['decile']:>6}{r['n']:>6}{r['predicted']:>11.3f}{r['observed']:>10.3f}")
    return "\n".join(lines)


def plan_table(results: dict[str, PlanResult]) -> str:
    lines = [f"{'rule':<22}{'overhauls':>10}{'caught':>8}{'of failing':>12}{'precision':>11}"]
    for name, r in results.items():
        lines.append(
            f"{name:<22}{r.overhauls:>10}{r.caught:>8}{r.total_failures:>12}{r.precision:>11.1%}"
        )
    return "\n".join(lines)
