"""`master-beat` command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .findings import build_report, sum_stems
from .io import StemError, load_stems, song_name, write_audio
from .master.chain import master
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


def _run(args: argparse.Namespace) -> int:
    stemset = load_stems(args.stems)
    profile = _profile(args)
    report = build_report(stemset, profile)
    if stemset.single_track:
        mix = stemset.stems[0].audio
    else:
        # Reuse the report's roles so run sums exactly what the report describes
        # (including any full-mix copies it found and excluded).
        mix = sum_stems(stemset, [s.role for s in report.stems])

    print(f"Mastering {stemset.source} against {profile.name} ({profile.source})...")
    result = master(mix, stemset.sr, profile, strength=args.strength)

    name = song_name(Path(stemset.source))
    out_dir = Path(args.out) if args.out else Path(stemset.source).parent / f"{name} master"
    files = []
    for v in result.versions:
        path = out_dir / f"{name} ({v.name}).wav"
        write_audio(path, v.audio, stemset.sr)
        files.append(str(path))

    out = text.render(report) + "\n" + text.render_master(result, report, files)
    (out_dir / "report.txt").write_text(out, encoding="utf-8")
    print(out)
    print(f"\nReport saved to {out_dir / 'report.txt'}")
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

    r = sub.add_parser("run", help="Master stems (or one bounce): writes loud + streaming WAVs and a report.")
    r.add_argument("stems", help="Folder or .zip of stems exported from FL, or one stereo bounce")
    r.add_argument("--genre", default="default", choices=available_presets(),
                   help="Genre preset to master toward (default: %(default)s)")
    r.add_argument("--ref", metavar="SONG", help="Master toward this reference song instead of a preset")
    r.add_argument("--strength", type=float, default=0.6, metavar="0-1",
                   help="How far the EQ moves toward the target (default: %(default)s)")
    r.add_argument("--out", metavar="FOLDER", help="Output folder (default: '<song> master' next to the input)")
    r.set_defaults(func=_run)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except StemError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
