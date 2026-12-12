import re

import pytest

from pump_life_forecaster.cli import main


def _clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"\s+", " ", text)


def test_cli_full_round_trip(tmp_path, capsys):
    work = str(tmp_path / "w")
    assert main(["--workdir", work, "simulate"]) == 0
    out = _clean(capsys.readouterr().out)
    assert "pumps: 240" in out and "(60.0%)" in out
    for kind in ("hazard", "failed-only", "censor-as-event"):
        assert main(["--workdir", work, "train", "--model", kind, "--epochs", "1"]) == 0
        assert f"trained {kind}: 1 epochs" in _clean(capsys.readouterr().out)
    assert main(["--workdir", work, "evaluate"]) == 0
    out = _clean(capsys.readouterr().out)
    assert "median-RUL bias" in out and "censor-as-event" in out and "decile" in out
    assert main(["--workdir", work, "plan", "--budget", "4"]) == 0
    out = _clean(capsys.readouterr().out)
    assert "crew budget: 4 overhauls a month" in out
    assert "hazard risk ranking" in out and "vibration threshold" in out


def test_cli_works_for_a_fleet_that_is_not_240_pumps(tmp_path, capsys):
    work = str(tmp_path / "w")
    assert main(["--workdir", work, "simulate", "--pumps", "120"]) == 0
    assert "pumps: 120" in _clean(capsys.readouterr().out)
    assert main(["--workdir", work, "train", "--epochs", "1"]) == 0
    assert main(["--workdir", work, "evaluate"]) == 0
    assert main(["--workdir", work, "plan", "--budget", "2"]) == 0
    assert "hazard risk ranking" in _clean(capsys.readouterr().out)


def test_cli_rejects_a_fleet_too_small_to_split(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--workdir", str(tmp_path), "simulate", "--pumps", "20"])
    assert "at least" in str(exc.value)
    assert not (tmp_path / "fleet.json").exists()


def test_cli_needs_a_fleet_first(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--workdir", str(tmp_path), "train"])
    assert "simulate" in str(exc.value)


def test_cli_rejects_unknown_model(tmp_path):
    with pytest.raises(SystemExit):
        main(["--workdir", str(tmp_path), "train", "--model", "bogus"])


def test_saved_model_reproduces_predictions(tmp_path, fleet, models, test_lm):
    from pump_life_forecaster.train import load_model, save_model

    path = tmp_path / "m.pt"
    save_model(models["hazard"], path)
    again = load_model(path)
    assert (again.survival(test_lm) == models["hazard"].survival(test_lm)).all()
    save_model(models["failed-only"], path)
    assert load_model(path).kind == "failed-only"
