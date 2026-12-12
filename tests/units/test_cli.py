import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from handson_ml3_notes.cli import app, main


def _write_notebook(path: Path, payload: Any) -> Path:
    """Serialize a notebook payload to disk for CLI testing."""
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_sort_counts_check_sort_and_errors(tmp_path: Path) -> None:
    """Exercise sort-counts success, check failure, and error paths."""
    runner = CliRunner()
    nb = _write_notebook(
        tmp_path / "01.ipynb",
        {
            "nbformat": 4,
            "cells": [{"cell_type": "code", "execution_count": 5, "outputs": []}],
        },
    )

    check_res = runner.invoke(app, ["sort-counts", str(nb), "--check"])
    assert check_res.exit_code == 1
    assert "needs sorting" in check_res.stdout

    sort_res = runner.invoke(app, ["sort-counts", str(nb)])
    assert sort_res.exit_code == 0
    assert "sorted" in sort_res.stdout

    already_res = runner.invoke(app, ["sort-counts", str(nb)])
    assert already_res.exit_code == 0
    assert "already sorted" in already_res.stdout

    missing_res = runner.invoke(app, ["sort-counts", str(tmp_path / "nope")])
    assert missing_res.exit_code == 1

    corrupt = _write_notebook(tmp_path / "bad.ipynb", {"nbformat": 4})
    bad_res = runner.invoke(app, ["sort-counts", str(corrupt)])
    assert bad_res.exit_code == 1


def test_cli_validate_and_stats_paths(tmp_path: Path) -> None:
    """Exercise validate and stats success and error exits."""
    runner = CliRunner()
    nb = _write_notebook(
        tmp_path / "01.ipynb",
        {
            "nbformat": 4,
            "cells": [{"cell_type": "markdown", "source": ["# Hello\n"]}],
        },
    )

    ok_val = runner.invoke(app, ["validate", str(tmp_path)])
    assert ok_val.exit_code == 0
    assert "Validated 1 notebook(s)" in ok_val.stdout

    ok_stats = runner.invoke(app, ["stats", str(tmp_path)])
    assert ok_stats.exit_code == 0
    assert "Hello" in ok_stats.stdout
    assert "Total: 1 notebooks" in ok_stats.stdout

    missing_val = runner.invoke(app, ["validate", str(tmp_path / "missing")])
    assert missing_val.exit_code == 1

    missing_stats = runner.invoke(app, ["stats", str(tmp_path / "missing")])
    assert missing_stats.exit_code == 1

    _write_notebook(
        nb,
        {
            "nbformat": 4,
            "cells": [
                {"cell_type": "markdown", "source": "![x](../images/missing.png)"}
            ],
        },
    )
    bad_val = runner.invoke(app, ["validate", str(nb)])
    assert bad_val.exit_code == 1


def test_cli_main_invokes_app(monkeypatch: Any) -> None:
    """Verify the console script entrypoint delegates to the Typer app."""
    called: list[bool] = []
    monkeypatch.setattr("handson_ml3_notes.cli.app", lambda: called.append(True))
    main()
    assert called == [True]
