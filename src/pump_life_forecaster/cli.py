"""Command line: simulate a fleet, train a model, evaluate, plan overhauls."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .data import MIN_PUMPS
from .evaluate import evaluate_models, planning_inputs, risk_table
from .plan import plan_by_risk, plan_by_vibration
from .report import calibration_table, plan_table, scores_table
from .sim import Fleet, FleetConfig, simulate_fleet
from .train import MODEL_KINDS, TrainConfig, load_model, save_model, train_model

FLEET_FILE = "fleet.json"


def _fleet(workdir: Path) -> Fleet:
    path = workdir / FLEET_FILE
    if not path.exists():
        raise SystemExit(f"no fleet in {workdir}; run `pump-life-forecaster simulate` first")
    cfg = json.loads(path.read_text())
    cfg["duty_probs"] = tuple(cfg["duty_probs"])
    cfg["duty_mult"] = tuple(cfg["duty_mult"])
    return simulate_fleet(FleetConfig(**cfg))


def _model_path(workdir: Path, kind: str) -> Path:
    return workdir / f"{kind}.pt"


def cmd_simulate(args: argparse.Namespace) -> int:
    if args.pumps < MIN_PUMPS:
        raise SystemExit(f"--pumps must be at least {MIN_PUMPS} to leave a usable test split")
    cfg = FleetConfig(n_pumps=args.pumps, seed=args.seed)
    fleet = simulate_fleet(cfg)
    args.workdir.mkdir(parents=True, exist_ok=True)
    (args.workdir / FLEET_FILE).write_text(json.dumps(cfg.__dict__, indent=2))
    print(f"pumps: {fleet.n_pumps}")
    print(f"cut-off week: {fleet.cutoff_week}")
    print(f"failures observed: {int(fleet.event.sum())}")
    print(f"still running (censored): {int((~fleet.event).sum())} ({fleet.censored_fraction:.1%})")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    fleet = _fleet(args.workdir)
    model = train_model(args.model, fleet, TrainConfig(epochs=args.epochs, seed=args.seed))
    save_model(model, _model_path(args.workdir, args.model))
    best = min(model.history)
    print(f"trained {args.model}: {len(model.history)} epochs, best validation loss {best:.4f}")
    return 0


def _trained(workdir: Path) -> dict:
    models = {}
    for kind in MODEL_KINDS:
        path = _model_path(workdir, kind)
        if path.exists():
            models[kind] = load_model(path)
    if not models:
        raise SystemExit("no trained models; run `pump-life-forecaster train` first")
    return models


def cmd_evaluate(args: argparse.Namespace) -> int:
    fleet = _fleet(args.workdir)
    models = _trained(args.workdir)
    print(scores_table(evaluate_models(models, fleet)))
    if "hazard" in models:
        print()
        print("calibration of P(fail <= 8 weeks), hazard model, test pumps")
        print(calibration_table(risk_table(models["hazard"], fleet)))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    fleet = _fleet(args.workdir)
    model = _trained(args.workdir).get("hazard")
    if model is None:
        raise SystemExit("the planner needs the hazard model; run `train --model hazard`")
    lm, p = planning_inputs(model, fleet)
    results = {
        "hazard risk ranking": plan_by_risk(lm, p, args.budget),
        "vibration threshold": plan_by_vibration(lm, args.budget),
    }
    print(f"crew budget: {args.budget} overhauls a month")
    print(plan_table(results))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pump-life-forecaster", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--workdir", type=Path, default=Path(".pump-life"))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="simulate a fleet and print its censoring summary")
    p.add_argument("--pumps", type=int, default=240)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("train", help="train one model on the saved fleet")
    p.add_argument("--model", choices=MODEL_KINDS, default="hazard")
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="score the trained models on the test pumps")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("plan", help="compare the risk ranking with a vibration rule")
    p.add_argument("--budget", type=int, default=4, help="overhauls per month")
    p.set_defaults(func=cmd_plan)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
