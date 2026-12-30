"""Command-line entry point for the ``tribikos`` package.

The CLI script is strictly registered as ``tribikos`` (never ``trib``) per the
namespace hygiene guardrail in ``BRIEF.md``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from tribikos import PHYSICAL_CORES_DEFAULT, __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``tribikos`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="tribikos",
        description=(
            "Tribikos — Solar-Concentrating MED Buoy Simulation & Parametric Workbench"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"tribikos {__version__}",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print architectural scaffold status and hardware worker defaults.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``tribikos`` CLI (architectural stub until Milestone 3 server wiring)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.status:
        print(
            f"tribikos {__version__} | Milestone 1 architectural scaffold "
            f"(physical_cores_default={PHYSICAL_CORES_DEFAULT})"
        )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
