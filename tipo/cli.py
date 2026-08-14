"""Small, stable command dispatcher for Tipo.

Subcommands intentionally delegate to the established scripts.  This keeps the
prediction and download behaviour unchanged while providing a release-ready
``tipo`` command.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .release import default_model_dir, resource_status


def _forward_to_legacy(module_name: str, argv: Sequence[str]) -> int:
    """Run an existing script's ``main`` with explicit arguments."""
    module = importlib.import_module(module_name)
    main = getattr(module, "main")
    result = main(list(argv))
    return 0 if result is None else int(result)


def _has_option(arguments: Sequence[str], option: str) -> bool:
    return option in arguments or any(item.startswith(f"{option}=") for item in arguments)


def _print_doctor(model_dir: Path) -> int:
    status = resource_status(model_dir)
    torch_available = importlib.util.find_spec("torch") is not None

    print(f"Tipo {__version__}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch installed: {'yes' if torch_available else 'no'}")
    print(f"Model directory: {model_dir}")
    for name, exists in status.items():
        print(f"{name}: {'ready' if exists else 'missing'}")

    if not torch_available or not all(status.values()):
        print("Status: not ready. Run `tipo download` and install a compatible PyTorch build.")
        return 1

    print("Status: ready for prediction.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tipo", description="Tipo bacterial functional classifier")
    parser.add_argument("--version", action="version", version=__version__)
    subcommands = parser.add_subparsers(dest="command", metavar="COMMAND")

    predict = subcommands.add_parser(
        "predict", help="predict one FNA genome (forwards options to pre.py)"
    )
    predict.add_argument("args", nargs=argparse.REMAINDER, help="use -i INPUT [-o OUTPUT] [--model-dir DIR]")

    download = subcommands.add_parser(
        "download", help="download and verify inference resources"
    )
    download.add_argument("args", nargs=argparse.REMAINDER, help="use [--output-dir DIR] [--list] [--force]")

    doctor = subcommands.add_parser("doctor", help="check runtime and local model resources")
    doctor.add_argument("--model-dir", type=Path, default=None, help="directory containing model resources")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)

    # The legacy commands own their option grammar. Dispatch them before the
    # outer parser sees flags such as ``-i`` so their original order survives.
    if arguments and arguments[0] in {"predict", "download"}:
        command, forwarded = arguments[0], arguments[1:]
        if forwarded in (["-h"], ["--help"]):
            if command == "predict":
                print("usage: tipo predict -i INPUT [-o OUTPUT] [--model-dir DIRECTORY]")
                print("Predict one FNA genome using the existing Tipo inference workflow.")
            else:
                print("usage: tipo download [--output-dir DIRECTORY] [--list] [--force]")
                print("Download and verify the pinned Tipo inference resources.")
            return 0

        if command == "predict":
            if not _has_option(forwarded, "--model-dir"):
                forwarded.extend(["--model-dir", str(default_model_dir())])
            return _forward_to_legacy("pre", forwarded)

        if not _has_option(forwarded, "--output-dir"):
            forwarded.extend(["--output-dir", str(default_model_dir())])
        return _forward_to_legacy("download_models", forwarded)

    parser = build_parser()
    parsed = parser.parse_args(arguments)

    if parsed.command is None:
        parser.print_help()
        return 0

    if parsed.command == "doctor":
        return _print_doctor((parsed.model_dir or default_model_dir()).expanduser())

    parser.error(f"unsupported command: {parsed.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
