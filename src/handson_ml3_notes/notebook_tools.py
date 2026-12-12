import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_IMAGE_LINK_PATTERN = re.compile(
    r"!\[[^\]]*\]\(([^)]+)\)|<img[^>]+src=[\"']([^\"']+)[\"']"
)
_EXTERNAL_PREFIXES = ("http://", "https://", "data:")


class NotebookError(Exception):
    """Raised when a notebook path or payload cannot be processed."""


@dataclass(frozen=True)
class NotebookStats:
    """Summary counts for a single Jupyter notebook."""

    path: Path
    title: str
    markdown_cells: int
    code_cells: int
    local_images: int

    @property
    def total_cells(self) -> int:
        """Return total markdown and code cells in the notebook."""
        return self.markdown_cells + self.code_cells


@dataclass(frozen=True)
class NotebookValidationResult:
    """Validation result for a single Jupyter notebook."""

    path: Path
    errors: tuple[str, ...]
    local_images_checked: int

    @property
    def is_valid(self) -> bool:
        """Return whether the notebook passed all checks."""
        return not self.errors


def collect_notebooks(target: Path) -> list[Path]:
    """Collect sorted ``.ipynb`` paths from a file or directory."""
    if not target.exists():
        raise NotebookError(f"Path does not exist: {target}")
    if target.is_file():
        if target.suffix != ".ipynb":
            raise NotebookError(f"Expected a .ipynb file: {target}")
        return [target]
    notebooks = sorted(target.glob("*.ipynb"))
    if not notebooks:
        raise NotebookError(f"No .ipynb files found in {target}")
    return notebooks


def load_notebook(path: Path) -> dict[str, Any]:
    """Load and parse a Jupyter notebook JSON document."""
    try:
        raw = path.read_text(encoding="utf-8")
        document = json.loads(raw)
    except OSError as exc:
        raise NotebookError(f"Failed to read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise NotebookError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise NotebookError(f"Notebook root must be a JSON object: {path}")
    return document


def _cell_source_text(cell: dict[str, Any]) -> str:
    """Return the normalized string source for a notebook cell."""
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(str(part) for part in source)
    return str(source)


def _extract_local_image_refs(markdown_text: str) -> list[str]:
    """Return relative local image references from markdown cell text."""
    refs: list[str] = []
    for match in _IMAGE_LINK_PATTERN.finditer(markdown_text):
        candidate = (match.group(1) or match.group(2) or "").strip()
        if not candidate or candidate.startswith(_EXTERNAL_PREFIXES):
            continue
        refs.append(candidate)
    return refs


def _extract_title(cells: list[Any], fallback: str) -> str:
    """Extract the first markdown H1 title, falling back to the filename."""
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "markdown":
            continue
        for line in _cell_source_text(cell).splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                return stripped[2:].strip()
    return fallback


def sort_execution_counts(
    notebook_path: Path,
    *,
    check_only: bool = False,
) -> bool:
    """Renumber executed code cells and outputs sequentially from 1.

    Args:
        notebook_path: Path to the ``.ipynb`` file to normalize.
        check_only: If true, report whether changes are needed without writing.

    Returns:
        ``True`` if the notebook required renumbering, ``False`` otherwise.
    """
    document = load_notebook(notebook_path)
    cells = document.get("cells")
    if not isinstance(cells, list):
        raise NotebookError(f"Notebook is missing a cells list: {notebook_path}")

    changed = False
    count = 1
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        if cell.get("execution_count") is None:
            continue
        if cell["execution_count"] != count:
            cell["execution_count"] = count
            changed = True
        outputs = cell.get("outputs")
        if isinstance(outputs, list):
            for output in outputs:
                if (
                    isinstance(output, dict)
                    and "execution_count" in output
                    and output["execution_count"] is not None
                    and output["execution_count"] != count
                ):
                    output["execution_count"] = count
                    changed = True
        count += 1

    if changed and not check_only:
        serialized = json.dumps(document, indent=1, ensure_ascii=False) + "\n"
        notebook_path.write_text(serialized, encoding="utf-8")
    return changed


def validate_notebook(notebook_path: Path) -> NotebookValidationResult:
    """Validate notebook JSON structure, nbformat metadata, and image links."""
    try:
        document = load_notebook(notebook_path)
    except NotebookError as exc:
        return NotebookValidationResult(
            path=notebook_path,
            errors=(str(exc),),
            local_images_checked=0,
        )

    errors: list[str] = []
    nbformat = document.get("nbformat")
    if not isinstance(nbformat, int) or nbformat < 4:
        errors.append(f"Unsupported or missing nbformat: {nbformat!r}")

    cells = document.get("cells")
    if not isinstance(cells, list) or not cells:
        errors.append("Notebook must contain a non-empty cells list.")
        return NotebookValidationResult(
            path=notebook_path,
            errors=tuple(errors),
            local_images_checked=0,
        )

    checked_images = 0
    for index, cell in enumerate(cells):
        if not isinstance(cell, dict):
            errors.append(f"Cell {index} is not a JSON object.")
            continue
        if cell.get("cell_type") != "markdown":
            continue
        for ref in _extract_local_image_refs(_cell_source_text(cell)):
            checked_images += 1
            resolved = (notebook_path.parent / ref).resolve()
            if not resolved.is_file():
                errors.append(f"Cell {index} references missing image: {ref}")

    return NotebookValidationResult(
        path=notebook_path,
        errors=tuple(errors),
        local_images_checked=checked_images,
    )


def summarize_notebook(notebook_path: Path) -> NotebookStats:
    """Compute title, markdown/code cell counts, and local image counts."""
    document = load_notebook(notebook_path)
    cells = document.get("cells")
    if not isinstance(cells, list):
        raise NotebookError(f"Notebook is missing a cells list: {notebook_path}")

    markdown_cells = 0
    code_cells = 0
    local_images = 0
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        cell_type = cell.get("cell_type")
        if cell_type == "markdown":
            markdown_cells += 1
            local_images += len(_extract_local_image_refs(_cell_source_text(cell)))
        elif cell_type == "code":
            code_cells += 1

    return NotebookStats(
        path=notebook_path,
        title=_extract_title(cells, fallback=notebook_path.stem),
        markdown_cells=markdown_cells,
        code_cells=code_cells,
        local_images=local_images,
    )
