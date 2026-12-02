"""Plain-text report: a stem table, the mix summary, then findings with reasons."""

from __future__ import annotations

from ..analyze import Analysis
from ..findings import SessionReport
from ..master.chain import MasterResult
from ..profiles import CEILING_DBTP, STREAMING_LUFS, ToneComparison, compare

_LABEL = {"fix": "FIX  ", "check": "CHECK", "info": "INFO "}


def _region_line(a: Analysis) -> str:
    return "  ".join(f"{k} {v:+.0f}" for k, v in a.regions_db.items())


def render(report: SessionReport) -> str:
    lines = [f"beat-master analysis: {report.source}", f"sample rate {report.sr} Hz", ""]

    if report.stems:
        lines += _stem_table(report) + [""]

    m = report.mix
    lines += [
        "Mix (sum of stems)" if report.stems else "Track",
        f"  loudness {m.lufs:.1f} LUFS | true peak {m.true_peak:+.1f} dBTP | peak-to-loudness {m.plr:.1f} dB",
        f"  stereo correlation {m.correlation:+.2f} | low-end side vs mid {m.low_side_db:.0f} dB",
    ]
    if report.tone:
        lines += [""] + _tone_table(report.tone)
    else:
        lines.append(f"  tonal balance (dB vs total): {_region_line(m)}")

    lines += ["", "Findings"]
    for f in report.findings:
        lines.append(f"  [{_LABEL[f.level]}] {f.where}: {f.what}")
        lines.append(f"           why: {f.why}")

    lines += [
        "",
        "Key: LUFS = perceived loudness. TP = true peak (the real waveform peak). PLR = peak-to-loudness",
        "ratio: how far peaks jump above the average, i.e. punch. corr = L/R correlation (+1 mono, <0 phase",
        "trouble). <100Hz = share of the stem's energy that is sub/bass.",
    ]
    return "\n".join(lines)


def _tone_table(tone: ToneComparison) -> list[str]:
    p = tone.profile
    lines = [
        f"Tonal balance vs {p.name} ({p.source}): {p.description}",
        f"  {'region':<11}{'yours':>7}{'target':>8}{'diff':>7}",
    ]
    for region, (yours, target, diff) in tone.regions.items():
        flag = "  <-- off" if abs(diff) > p.tolerance_db else ""
        lines.append(f"  {region:<11}{yours:7.1f}{target:8.1f}{diff:+7.1f}{flag}")
    verdict = "on target" if tone.score < 1 else "close" if tone.score < 1.5 else "off target"
    lines.append(f"  overall tonal distance {tone.score:.2f} ({verdict}; under 1.0 = within tolerance)")
    lines.append(f"  mastering targets: loud {p.loud_lufs:.1f} LUFS, streaming {STREAMING_LUFS:.0f} LUFS, "
                 f"peaks <= {CEILING_DBTP:.0f} dBTP, finished punch (PLR) ~{p.plr:.0f} dB")
    return lines


def _stem_table(report: SessionReport) -> list[str]:
    lines = []
    name_w = max([len(s.name) for s in report.stems] + [4])
    lines.append(f"{'stem':<{name_w}}  {'role':<8} {'LUFS':>6} {'TP dB':>6} {'PLR':>5} {'corr':>5} {'<100Hz':>6}")
    lines.append("-" * (name_w + 44))
    for s in report.stems:
        a = s.analysis
        if a.silent:
            lines.append(f"{s.name:<{name_w}}  {s.role.value:<8} {'silent':>6}")
            continue
        lines.append(
            f"{s.name:<{name_w}}  {s.role.value:<8} {a.lufs:6.1f} {a.true_peak:+6.1f} {a.plr:5.1f} "
            f"{a.correlation:+5.2f} {a.low_share:6.0%}"
        )
    return lines


def render_master(result: MasterResult, report: SessionReport, files: list[str]) -> str:
    """Mastering section: what the chain did and what came out."""
    profile = report.tone.profile if report.tone else None
    lines = ["", "Mastering", "  tonal EQ applied (change per region, dB):"]
    lines.append("    " + "  ".join(f"{k} {v:+.1f}" for k, v in result.eq.region_gains_db.items()))
    lines.append(f"  {'version':<10}{'target':>8}{'LUFS':>7}{'TP dBTP':>9}{'PLR':>6}{'gain in':>9}{'max GR':>8}{'avg GR':>8}")
    for v in result.versions:
        a = v.analysis
        lines.append(f"  {v.name:<10}{v.target_lufs:8.1f}{a.lufs:7.1f}{a.true_peak:+9.1f}{a.plr:6.1f}"
                     f"{v.gain_db:+9.1f}{v.limiter.max_reduction_db:8.1f}{v.limiter.avg_reduction_db:8.1f}")
    if profile:
        after = compare(result.versions[0].analysis, profile)
        lines.append(f"  tonal distance to {profile.name}: {report.tone.score:.2f} before -> {after.score:.2f} after "
                     "(under 1.0 = within tolerance)")
    lines.append("  gain in = level added before the limiter; GR = gain reduction (how hard the limiter worked).")
    for n in result.notes:
        lines.append(f"  note: {n}")
    lines += ["", "Files"] + [f"  {f}" for f in files]
    return "\n".join(lines)
