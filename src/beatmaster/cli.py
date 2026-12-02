"""`master-beat` command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .findings import build_report
from .io import StemError, load_stems
from .profiles import available_presets, load_preset, load_reference
from .report import text


def _profile(args: argparse.Namespace):
    # A reference track is real data about the sound you want, so it wins
    # over a genre preset when both are given.
    return load_reference(args.ref) if args.ref else load_preset(args.genre)


def _analyze(args: argparse.Namespace) -> int:
    stemset = load_stems(args.stems)
    out = text.render(build_report(stemset, _profile(args)))
    print(out)
    if args.save:
        dest = Path(args.save)
        dest.write_text(out, encoding="utf-8")
        print(f"\nSaved to {dest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="master-beat", description="Mix-fix and master a beat from FL stems.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("analyze", help="Measure stems and list problems. Changes nothing.")
    p.add_argument("stems", help="Folder or .zip of stems exported from FL, or one song file")
    p.add_argument("--genre", default="default", choices=available_presets(),
                   help="Genre preset to compare against (default: %(default)s)")
    p.add_argument("--ref", metavar="SONG", help="Compare against this reference song instead of a preset")
    p.add_argument("--save", metavar="FILE", help="Also write the report to this file")
    p.set_defaults(func=_analyze)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except StemError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
