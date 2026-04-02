"""CLI entrypoint for kimi-k2-optimizer."""

import typer

app = typer.Typer(no_args_is_help=True)


@app.command()
def version() -> None:
    """Print package version."""
    typer.echo("kimi-k2-optimizer 0.1.0")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
