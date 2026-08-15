from __future__ import annotations

import typer

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Discover and validate comparable product listings.",
)


@app.callback()
def main() -> None:
    """Product research command line interface."""


@app.command()
def version() -> None:
    """Print the installed application version."""
    from product_research import __version__

    typer.echo(__version__)
