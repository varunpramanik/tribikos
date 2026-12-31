"""Command-line entry point for the ``tribikos`` package.

The CLI script is strictly registered as ``tribikos`` (never ``trib``) per the
namespace hygiene guardrail in ``BRIEF.md``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import uvicorn

from tribikos import PHYSICAL_CORES_DEFAULT, __version__
from tribikos.kernels import is_mojo_available
from tribikos.schemas import FFI_ABI_VERSION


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
        help="Print runtime status, Mojo AVX2 availability, and hardware worker defaults.",
    )

    subparsers = parser.add_subparsers(dest="command")
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the local FastAPI workbench server (single worker to cap native threads).",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind TCP port (default: 8000).",
    )
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable uvicorn auto-reload for local backend development.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``tribikos`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.status:
        mojo_ready = is_mojo_available()
        print(
            f"tribikos {__version__} | "
            f"mojo_available={mojo_ready} "
            f"(ffi_abi_version={FFI_ABI_VERSION}, "
            f"physical_cores_default={PHYSICAL_CORES_DEFAULT})"
        )
        return 0

    if args.command == "serve":
        # Mandatory workers=1 so process-wide _SIMULATE_SEMAPHORE (single-flight
        # /api/simulate with disconnect coalescing) and _SWEEP_SEMAPHORE (1 active
        # 2-worker native sweep) cap compute concurrency on Kaby Lake.
        uvicorn.run(
            "tribikos.api.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            workers=1,
        )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
