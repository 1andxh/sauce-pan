"""Phase 0: can Python (via Spotify's pedalboard) load and run Waves plugins?

Run on the Windows machine where Waves 15 is installed and licensed:

    pip install pedalboard numpy
    python tools/waves_spike.py

Why this is a separate test: Waves doesn't ship one .vst3 file per plugin.
It ships a "WaveShell" — one file that contains every Waves plugin inside it.
A host has to open the shell and then ask for a specific plugin by name.
pedalboard supports that, but licensing/shell quirks mean we only trust it
after seeing it work on your machine.
"""

import glob
import sys

import numpy as np
import pedalboard

SEARCH = [
    r"C:\Program Files\Common Files\VST3\WaveShell*.vst3",
    r"C:\Program Files\Common Files\VST3\**\WaveShell*.vst3",
]

shells = sorted({p for pattern in SEARCH for p in glob.glob(pattern, recursive=True)})
if not shells:
    sys.exit("No WaveShell*.vst3 found. Check Waves Central installed the VST3 format.")

print("Found shells:")
for s in shells:
    print("  ", s)

shell = shells[-1]
try:
    names = pedalboard.VST3Plugin.get_plugin_names_for_file(shell)
except Exception as e:  # noqa: BLE001 - we want to see any failure
    sys.exit(f"Could not open {shell}: {e!r}")

print(f"\n{len(names)} plugins inside {shell}")
wanted = [n for n in names if any(k in n for k in ("L2", "C6", "Q10", "L3", "SSL", "API"))]
for n in wanted[:30]:
    print("  ", n)

# Try actually processing audio through one limiter.
target = next((n for n in names if n.startswith("L2")), None) or (wanted[0] if wanted else names[0])
print(f"\nLoading '{target}' and processing 2 s of noise...")
plugin = pedalboard.load_plugin(shell, plugin_name=target)
audio = (np.random.default_rng(0).standard_normal((2, 88200)) * 0.3).astype(np.float32)
out = plugin(audio, 44100)
print("Parameters:", list(plugin.parameters.keys())[:15])
print(f"In peak {np.abs(audio).max():.3f} -> out peak {np.abs(out).max():.3f}")
print("\nSUCCESS: Waves works from Python. Paste this whole output back to Claude.")
