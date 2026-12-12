#!/usr/bin/env python3
"""Unified v6 evaluation entry point.

The public interface follows NSG-VD's single-entry evaluation style.  The
reference mode selects either the unchanged fixed-reference implementation or
the unchanged per-query CLIP Top-100 implementation.
"""

from __future__ import annotations

import argparse
import sys

from evaluation import clip_topn, fixed


REFERENCE_MODES = ("original", "clip_topn")


def split_reference_mode(argv: list[str]) -> tuple[str, list[str]]:
    """Read and remove the dispatcher-only reference-mode argument."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--reference-mode",
        choices=REFERENCE_MODES,
        default="original",
    )
    options, remaining = parser.parse_known_args(argv)
    return options.reference_mode, remaining


def main(argv: list[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    reference_mode, remaining = split_reference_mode(arguments)
    if reference_mode == "original":
        fixed.main(remaining)
    elif reference_mode == "clip_topn":
        clip_topn.main(remaining)
    else:  # pragma: no cover - argparse validates choices.
        raise ValueError(f"unsupported reference mode: {reference_mode}")


if __name__ == "__main__":
    main()
