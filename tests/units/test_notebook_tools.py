import json
from pathlib import Path
from typing import Any

import pytest

from handson_ml3_notes.notebook_tools import (
    NotebookError,
    collect_notebooks,
    load_notebook,
    sort_execution_counts,
    summarize_notebook,
    validate_notebook,
)


def _write_notebook(path: Path, payload: Any) -> Path:
    """Serialize a notebook payload to disk for testing."""
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_collect_notebooks_supports_file_and_directory(
    tmp_path: Path,
) -> None:
    """Collect notebooks from a single file or a sorted directory."""
    nb_b = _write_notebook(tmp_path / "02_b.ipynb", {"cells": []})
    nb_a = _write_notebook(tmp_path / "01_a.ipynb", {"cells": []})
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    assert collect_notebooks(nb_a) == [nb_a]
    assert collect_notebooks(tmp_path) == [nb_a, nb_b]


def test_collect_notebooks_rejects_missing_wrong_suffix_and_empty_dir(
    tmp_path: Path,
) -> None:
    """Reject missing paths, non-ipynb files, and empty directories."""
    with pytest.raises(NotebookError, match="does not exist"):
        collect_notebooks(tmp_path / "missing.ipynb")

    wrong_file = tmp_path / "readme.md"
    wrong_file.write_text("# hi", encoding="utf-8")
    with pytest.raises(NotebookError, match="Expected a .ipynb file"):
        collect_notebooks(wrong_file)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(NotebookError, match="No .ipynb files found"):
        collect_notebooks(empty_dir)


def test_load_notebook_rejects_unreadable_invalid_json_and_non_object(
    tmp_path: Path,
) -> None:
    """Raise NotebookError on I/O, JSON syntax, or root type failures."""
    with pytest.raises(NotebookError, match="Failed to read"):
        load_notebook(tmp_path / "missing.ipynb")

    bad_json = tmp_path / "bad.ipynb"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(NotebookError, match="Invalid JSON"):
        load_notebook(bad_json)

    list_root = _write_notebook(tmp_path / "list.ipynb", ["not", "object"])
    with pytest.raises(NotebookError, match="JSON object"):
        load_notebook(list_root)


def test_sort_execution_counts_normalizes_cells_and_outputs(
    tmp_path: Path,
) -> None:
    """Renumber executed code cells and outputs sequentially from 1."""
    nb = _write_notebook(
        tmp_path / "sample.ipynb",
        {
            "nbformat": 4,
            "cells": [
                "non-dict-cell",
                {"cell_type": "markdown", "source": ["# Title\n"]},
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "source": ["x = 1"],
                    "outputs": [],
                },
                {
                    "cell_type": "code",
                    "execution_count": 7,
                    "source": ["x = 2"],
                    "outputs": [
                        "ignored-output",
                        {"output_type": "stream", "text": ["hi"]},
                        {"output_type": "execute_result", "execution_count": 7},
                        {"output_type": "execute_result", "execution_count": None},
                    ],
                },
                {
                    "cell_type": "code",
                    "execution_count": 2,
                    "source": ["x = 3"],
                    "outputs": [
                        {"output_type": "execute_result", "execution_count": 9},
                    ],
                },
                {
                    "cell_type": "code",
                    "execution_count": 3,
                    "source": ["x = 4"],
                    "outputs": "not-a-list",
                },
            ],
        },
    )

    assert sort_execution_counts(nb, check_only=True) is True
    assert sort_execution_counts(nb, check_only=False) is True
    assert sort_execution_counts(nb, check_only=False) is False

    raw = nb.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    doc = json.loads(raw)
    assert doc["cells"][3]["execution_count"] == 1
    assert doc["cells"][3]["outputs"][2]["execution_count"] == 1
    assert doc["cells"][4]["execution_count"] == 2
    assert doc["cells"][4]["outputs"][0]["execution_count"] == 2
    assert doc["cells"][5]["execution_count"] == 3


def test_sort_execution_counts_rejects_missing_cells(tmp_path: Path) -> None:
    """Raise NotebookError when cells key is missing or not a list."""
    nb = _write_notebook(tmp_path / "nocells.ipynb", {"nbformat": 4})
    with pytest.raises(NotebookError, match="missing a cells list"):
        sort_execution_counts(nb)


def test_validate_notebook_checks_schema_and_local_images(
    tmp_path: Path,
) -> None:
    """Validate nbformat, cells, markdown/HTML images, and external URLs."""
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "ok.png").write_bytes(b"png")
    nb_dir = tmp_path / "notebooks"
    nb_dir.mkdir()

    valid_nb = _write_notebook(
        nb_dir / "valid.ipynb",
        {
            "nbformat": 4,
            "cells": [
                {
                    "cell_type": "markdown",
                    "source": [
                        "# Chapter 1\n",
                        "![ok](../images/ok.png)\n",
                        '<img src="../images/ok.png" />\n',
                        "![web](https://example.com/pic.png)\n",
                        "![empty]()\n",
                    ],
                },
                {"cell_type": "code", "source": "print(1)"},
            ],
        },
    )
    res = validate_notebook(valid_nb)
    assert res.is_valid is True
    assert res.local_images_checked == 2

    broken_nb = _write_notebook(
        nb_dir / "broken.ipynb",
        {
            "nbformat": 3,
            "cells": [
                "bad-cell",
                {
                    "cell_type": "markdown",
                    "source": "![missing](../images/nope.png)",
                },
            ],
        },
    )
    broken_res = validate_notebook(broken_nb)
    assert broken_res.is_valid is False
    assert broken_res.local_images_checked == 1
    assert any("nbformat" in e for e in broken_res.errors)
    assert any("not a JSON object" in e for e in broken_res.errors)
    assert any("missing image" in e for e in broken_res.errors)


def test_validate_notebook_handles_invalid_json_and_empty_cells(
    tmp_path: Path,
) -> None:
    """Return validation errors for corrupt JSON or empty cell lists."""
    corrupt = tmp_path / "corrupt.ipynb"
    corrupt.write_text("{broken", encoding="utf-8")
    corrupt_res = validate_notebook(corrupt)
    assert corrupt_res.is_valid is False

    empty_cells = _write_notebook(
        tmp_path / "empty.ipynb", {"nbformat": 4, "cells": []}
    )
    empty_res = validate_notebook(empty_cells)
    assert empty_res.is_valid is False
    assert any("non-empty cells list" in e for e in empty_res.errors)


def test_summarize_notebook_extracts_title_counts_and_fallback(
    tmp_path: Path,
) -> None:
    """Count markdown cells, code cells, local images, and H1 title."""
    titled = _write_notebook(
        tmp_path / "01_demo.ipynb",
        {
            "nbformat": 4,
            "cells": [
                "ignored",
                {"cell_type": "raw", "source": "raw"},
                {
                    "cell_type": "markdown",
                    "source": ["intro\n", "# Demo Chapter\n", "![a](a.png)"],
                },
                {"cell_type": "code", "source": ["1 + 1"]},
            ],
        },
    )
    stats = summarize_notebook(titled)
    assert stats.title == "Demo Chapter"
    assert stats.markdown_cells == 1
    assert stats.code_cells == 1
    assert stats.total_cells == 2
    assert stats.local_images == 1

    untitled = _write_notebook(
        tmp_path / "02_untitled.ipynb",
        {
            "nbformat": 4,
            "cells": [{"cell_type": "markdown", "source": "no heading here"}],
        },
    )
    assert summarize_notebook(untitled).title == "02_untitled"

    nocells = _write_notebook(tmp_path / "bad.ipynb", {"nbformat": 4})
    with pytest.raises(NotebookError, match="missing a cells list"):
        summarize_notebook(nocells)
