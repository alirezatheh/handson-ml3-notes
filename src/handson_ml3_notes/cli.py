from pathlib import Path
from typing import Annotated

import typer

from handson_ml3_notes.notebook_tools import (
    NotebookError,
    collect_notebooks,
    sort_execution_counts,
    summarize_notebook,
    validate_notebook,
)

app = typer.Typer(
    name="homl-tools",
    help="Validate, summarize, and normalize handson-ml3-notes notebooks.",
    no_args_is_help=True,
)


@app.command("sort-counts")
def sort_counts_command(
    target: Annotated[
        Path,
        typer.Argument(help="Notebook file or directory of .ipynb files."),
    ],
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Exit with status 1 if any notebook needs renumbering.",
        ),
    ] = False,
) -> None:
    """Renumber executed code cells and outputs sequentially from 1."""
    try:
        notebooks = collect_notebooks(target)
    except NotebookError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    changed_paths: list[Path] = []
    for notebook in notebooks:
        try:
            changed = sort_execution_counts(notebook, check_only=check)
        except NotebookError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        if changed:
            changed_paths.append(notebook)
            verb = "needs sorting" if check else "sorted"
            typer.echo(f"{notebook}: {verb}")

    if check and changed_paths:
        raise typer.Exit(code=1)
    if not changed_paths:
        typer.echo(f"All {len(notebooks)} notebook(s) already sorted.")


@app.command("validate")
def validate_command(
    target: Annotated[
        Path,
        typer.Argument(help="Notebook file or directory of .ipynb files."),
    ] = Path("notebooks"),
) -> None:
    """Validate notebook JSON structure, nbformat, and local image links."""
    try:
        notebooks = collect_notebooks(target)
    except NotebookError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    total_images = 0
    failed = False
    for notebook in notebooks:
        result = validate_notebook(notebook)
        total_images += result.local_images_checked
        if not result.is_valid:
            failed = True
            for error in result.errors:
                typer.echo(f"{notebook}: {error}", err=True)

    if failed:
        raise typer.Exit(code=1)
    typer.echo(
        f"Validated {len(notebooks)} notebook(s) and "
        f"{total_images} local image link(s)."
    )


@app.command("stats")
def stats_command(
    target: Annotated[
        Path,
        typer.Argument(help="Notebook file or directory of .ipynb files."),
    ] = Path("notebooks"),
) -> None:
    """Print chapter cell counts and local image counts."""
    try:
        notebooks = collect_notebooks(target)
        stats_list = [summarize_notebook(nb) for nb in notebooks]
    except NotebookError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    total_md = sum(item.markdown_cells for item in stats_list)
    total_code = sum(item.code_cells for item in stats_list)
    total_images = sum(item.local_images for item in stats_list)
    for item in stats_list:
        typer.echo(
            f"{item.path.name}: {item.markdown_cells} md / "
            f"{item.code_cells} code / {item.local_images} images "
            f"({item.title})"
        )
    typer.echo(
        f"Total: {len(stats_list)} notebooks, {total_md} md, "
        f"{total_code} code, {total_images} images."
    )


def main() -> None:
    """Run the homl-tools CLI application."""
    app()
