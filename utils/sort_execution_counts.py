from pathlib import Path
from typing import Annotated

import typer

from handson_ml3_notes.notebook_tools import (
    NotebookError,
    sort_execution_counts,
)


def main(
    notebook_filepath: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Exit with status 1 if renumbering is needed.",
        ),
    ] = False,
) -> None:
    """Sort execution counts in a Jupyter notebook in ascending order."""
    try:
        changed = sort_execution_counts(notebook_filepath, check_only=check)
    except NotebookError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if check and changed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    typer.run(main)
