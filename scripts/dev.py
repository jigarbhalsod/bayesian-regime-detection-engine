"""Cross-platform shortcuts for the repository development checks."""

import argparse
import subprocess
import sys
from collections.abc import Sequence

COMMANDS: dict[str, tuple[str, ...]] = {
    "lint": ("uv", "run", "ruff", "check", "."),
    "format": ("uv", "run", "ruff", "format", "."),
    "typecheck": ("uv", "run", "mypy", "src/regime_engine"),
    "test": (
        "uv",
        "run",
        "pytest",
        "--cov=regime_engine",
        "--cov-report=term-missing",
    ),
}


def run_task(task: str) -> int:
    """Run one development task, or the complete non-mutating check set."""
    tasks = (
        (
            (
                "lint",
                ("uv", "run", "ruff", "check", "."),
            ),
            (
                "format check",
                ("uv", "run", "ruff", "format", "--check", "."),
            ),
            (
                "typecheck",
                ("uv", "run", "mypy", "src/regime_engine"),
            ),
            (
                "test",
                (
                    "uv",
                    "run",
                    "pytest",
                    "--cov=regime_engine",
                    "--cov-report=term-missing",
                ),
            ),
        )
        if task == "check"
        else ((task, COMMANDS[task]),)
    )

    for name, command in tasks:
        print(f"\n> {name}: {' '.join(command)}", flush=True)
        try:
            result = subprocess.run(command, check=False)
        except OSError as error:
            print(f"Unable to run {command[0]}: {error}", file=sys.stderr)
            return 1
        if result.returncode != 0:
            return result.returncode
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse a task name and return the invoked command's exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=(*COMMANDS, "check"),
        help="lint, format, typecheck, test, or run all checks",
    )
    arguments = parser.parse_args(argv)
    return run_task(arguments.task)


if __name__ == "__main__":
    raise SystemExit(main())
