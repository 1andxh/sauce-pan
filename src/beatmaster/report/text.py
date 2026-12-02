"""Plain-text report: a stem table, the mix summary, then findings with reasons."""

from __future__ import annotations

from ..analyze import Analysis
from ..findings import SessionReport

_LABEL = {"fix": "FIX  ", "check": "CHECK", "info": "INFO "}


def _region_line(a: Analysis) -> str:
    return "  ".join(f"{k} {v:+.0f}" for k, v in a.regions_db.items())


def render(report: SessionReport) -> str:
    lines = [f"beat-master analysis: {report.source}", f"sample rate {report.sr} Hz", ""]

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

    m = report.mix
    lines += [
        "",
        "Mix (sum of stems)",
        f"  loudness {m.lufs:.1f} LUFS | true peak {m.true_peak:+.1f} dBTP | peak-to-loudness {m.plr:.1f} dB",
        f"  stereo correlation {m.correlation:+.2f} | low-end side vs mid {m.low_side_db:.0f} dB",
        f"  tonal balance (dB vs total): {_region_line(m)}",
        "",
        "Findings",
    ]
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
