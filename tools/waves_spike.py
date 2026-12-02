"""Phase 0: can Python (via Spotify's pedalboard) load and run Waves plugins?

Run on the Windows machine where Waves is installed and licensed:

    uv run --with pedalboard python tools/waves_spike.py

Why this is a separate test: Waves doesn't ship one .vst3 file per plugin.
It ships "WaveShells" — container files that hold the plugins installed at
that version (WaveShell1-VST3 14.12 holds what was installed with v14.12, and
so on). A host opens a shell and asks for a plugin by name. So we search
*every* shell, not just the newest one.
"""

import glob
import sys

import numpy as np
import pedalboard

SEARCH = [
    r"C:\Program Files\Common Files\VST3\WaveShell*.vst3",
    r"C:\Program Files\Common Files\VST3\**\WaveShell*.vst3",
]

# Plugin families useful for mixing/mastering, by name prefix.
USEFUL = {
    "limiter": ("L1", "L2", "L3", "L4", "WLM"),
    "compressor": ("C1", "C4", "C6", "Renaissance Comp", "R-Comp", "SSL", "API-2500", "CLA-2A", "CLA-76",
                   "Abbey Road", "MV2", "Kramer", "dbx", "PIE"),
    "eq": ("Q10", "H-EQ", "F6", "Renaissance Eq", "REQ", "LinEQ", "PuigTec", "API-550", "API-560", "Scheps 73"),
    "multiband": ("LinMB", "C4", "C6", "Vitamin"),
    "saturation/bass": ("MaxxBass", "RBass", "Renaissance Bass", "Submarine", "J37", "Kramer Tape", "Abbey Road Saturator"),
    "stereo": ("S1", "Center", "PAZ", "Brauer"),
}

shells = sorted({p for pattern in SEARCH for p in glob.glob(pattern, recursive=True)})
if not shells:
    sys.exit("No WaveShell*.vst3 found. Check Waves Central installed the VST3 format.")

where: dict[str, str] = {}  # plugin name -> shell it lives in (newest wins)
for shell in shells:
    try:
        names = pedalboard.VST3Plugin.get_plugin_names_for_file(shell)
    except Exception as e:  # noqa: BLE001 - we want to see any failure
        print(f"Could not open {shell}: {e!r}")
        continue
    print(f"{len(names):4d} plugins in {shell}")
    for n in names:
        where[n] = shell

print(f"\n{len(where)} plugins in total.\n")
for family, prefixes in USEFUL.items():
    found = sorted(n for n in where if n.startswith(prefixes))
    print(f"{family:16s} {', '.join(found) if found else '(none)'}")

print("\nAll plugin names:")
print(", ".join(sorted(where)))

# Process noise through a real limiter, the most important plugin for us.
limiters = sorted(n for n in where if n.startswith(USEFUL["limiter"]))
if not limiters:
    sys.exit("\nNo Waves limiter found. Hosting works, but the chain will use built-in processing.")
# Waves ships "<name> Mono" and "<name> Stereo"; our audio is stereo, so a
# Mono instance rejects it. Prefer Stereo variants.
stereo_first = sorted(limiters, key=lambda n: "Stereo" not in n)
target = next((n for n in stereo_first if n.startswith("L2")), stereo_first[0])
print(f"\nLoading '{target}' from {where[target]} and processing 2 s of noise...")
plugin = pedalboard.load_plugin(where[target], plugin_name=target)
audio = (np.random.default_rng(0).standard_normal((2, 88200)) * 0.3).astype(np.float32)
out = plugin(audio, 44100)
print("Parameters:", list(plugin.parameters.keys()))
print(f"In peak {np.abs(audio).max():.3f} -> out peak {np.abs(out).max():.3f}")
print("(A working limiter should hold the out peak at or below its ceiling, ~1.0 or less.)")
print("\nDone. Paste this whole output back to Claude.")
