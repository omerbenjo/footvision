from __future__ import annotations

from typer.testing import CliRunner

from footvision.cli import app

runner = CliRunner()


def test_help_lists_commands() -> None:
    r = runner.invoke(app, ["--help"])
    assert r.exit_code == 0
    for cmd in ("run", "render", "weights", "eval", "court"):
        assert cmd in r.output


def test_eval_ball_on_fixture(tmp_path) -> None:  # type: ignore[no-untyped-def]
    r = runner.invoke(
        app,
        [
            "eval",
            "ball",
            "--manifest",
            "tests/fixtures/eval/manifest.yaml",
            "--results-dir",
            str(tmp_path),
        ],
    )
    assert r.exit_code == 0, r.output
    assert "OVERALL" in r.output and "0.800" in r.output


def test_later_phase_evals_exit_2() -> None:
    for name in ("rally", "touches", "players"):
        r = runner.invoke(app, ["eval", name])
        assert r.exit_code == 2
        assert "Phase" in r.output
