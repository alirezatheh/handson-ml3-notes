from pathlib import Path

from handson_ml3_notes.notebook_tools import (
    collect_notebooks,
    summarize_notebook,
    validate_notebook,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_all_repository_notebooks_and_local_images_are_valid() -> None:
    """Validate every chapter notebook and local image reference in repo."""
    notebooks = collect_notebooks(REPO_ROOT / "notebooks")
    assert len(notebooks) == 20

    total_images = 0
    total_code_cells = 0
    for notebook in notebooks:
        validation = validate_notebook(notebook)
        assert validation.is_valid, f"{notebook.name}: {validation.errors}"
        total_images += validation.local_images_checked
        stats = summarize_notebook(notebook)
        total_code_cells += stats.code_cells

    assert total_images == 109
    assert total_code_cells == 1867
