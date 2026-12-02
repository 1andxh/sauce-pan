# sauce-pan

A command-line tool that takes the stems of a beat exported from FL Studio,
finds what's holding the mix back, fixes it, and masters it to a loud,
industry-style profile that holds up on phones, monitors and big systems.

The command it installs is `master-beat`.

> **Status:** early. Two commands work today:
> - `master-beat analyze` measures every stem and the summed mix, compares the
>   tonal balance against a genre preset or a reference song, and explains in
>   plain language what's wrong and why.
> - `master-beat run` masters the summed stems (or a single bounce): tonal EQ
>   toward the profile, then a true-peak limiter, written as a **loud** and a
>   **streaming** (-14 LUFS) version with a report.
>
> Per-stem mix fixing and the louder clipper chain are coming in later phases
> (see [Roadmap](#roadmap)).

---

## Why stems, not a finished bounce

Mastering a stereo bounce can change loudness, overall EQ and width, but it
can't pull apart two sounds that are already blended. If the kick and 808
fight at 50 Hz, a mastering EQ cut hurts both. With stems, each sound can be
treated on its own (bass kept mono, rumble cut from the keys, the 808 ducked
only while the kick hits) and then summed back into the beat.

## Quick start

### 1. Export stems from FL Studio
- **File > Export > WAV**, tick **Split mixer tracks**.
- **Name every insert that makes sound** (select it, press F2): `Kick`, `808`,
  `Snare`, `Hats`, `Perc`, `Keys`, `Vox`... The file names decide how each stem
  is treated. An unnamed insert that's mostly sub is guessed to be a kick/808.
- **Keep the effects on your inserts.** Each stem is recorded after its
  insert's effects and fader, so your mixing choices come with it.
- **Bypass loudness plugins on the Master channel** (Fruity Limiter, Maximus,
  Soundgoodizer...). Stems are recorded *before* the Master channel, so master
  effects never reach them, and loudness is this tool's job anyway.
- **Route inserts straight to Master.** If several inserts feed a bus insert
  (e.g. a "Drums" group), the export writes each sound into its own file *and*
  into the bus file, and summing them would double those sounds.
- FL also writes `Master` and `Current` files. Both are copies of the whole
  mix and are left out of the sum automatically (so is any other file that is
  identical to the master).

### 2. Install (Windows or macOS)
Needs [uv](https://docs.astral.sh/uv/) and git.

```powershell
winget install astral-sh.uv        # macOS: brew install uv
git clone https://github.com/1andxh/sauce-pan.git
cd sauce-pan
uv sync                            # installs Python 3.12 + dependencies into .venv
```

### 3. Run
```powershell
uv run master-beat analyze "C:\Beats\Night Drive_stems"                  # vs the default profile
uv run master-beat analyze "C:\Beats\Night Drive_stems" --genre trap     # vs a genre preset
uv run master-beat analyze "C:\Beats\Night Drive_stems" --ref "C:\Refs\song.wav"  # vs a real song
uv run master-beat analyze "C:\Beats\Night Drive_stems.zip" --save report.txt
uv run master-beat analyze "C:\Refs\song.wav" --genre trap               # measure a finished song
```
A folder, a `.zip` of the folder, or a single finished song all work.

### 4. Master
```powershell
uv run master-beat run "C:\Beats\Night Drive_stems" --genre trap
uv run master-beat run "C:\Beats\Night Drive_stems" --ref "C:\Refs\song.wav"
uv run master-beat run "C:\Beats\Night Drive.wav" --genre afrobeats   # a stereo bounce works too
```
Writes a folder next to the input:
```
Night Drive master\
  Night Drive (loud).wav        <- genre loudness (e.g. -7 LUFS for trap), peaks <= -1 dBTP
  Night Drive (streaming).wav   <- -14 LUFS, what Spotify/YouTube play at anyway; keeps more punch
  report.txt                    <- findings + what the mastering did
```
Options: `--strength 0-1` (how far the EQ moves toward the target, default
0.6), `--out FOLDER`.

**Why two versions?** Streaming services turn loud songs *down* to about
-14 LUFS. A loud master gets turned down but keeps its flattened peaks, so it
can sound smaller there than a dynamic master. The loud version is for
everywhere else: sending to artists, phones, systems, DJs.

**If the loud version falls short of the target**, the report says so. The
limiter is capped at 12 dB of peak reduction, because beyond that kicks and
snares lose their snap. Falling short usually means the low end dominates: sub
bass uses up peak headroom but counts for little in measured loudness. The
clipper in phase 6 is what lets trap-style masters get to -7 cleanly.

Genres: `default`, `trap`, `drill`, `afrobeats`, `rnb`.

## Genre presets vs reference songs

Both describe the same thing: what a finished track in that style measures
(tonal balance across 29 one-third-octave bands, loudness, punch, width).

- **Presets** (`src/beatmaster/presets/*.toml`) are written as a readable
  recipe: a slope (music has more energy low than high), roll-offs at the
  extremes, and bumps for genre character (trap's 808 sub, amapiano's log-drum
  range). They are informed starting estimates, not measurements; phase 8
  replaces them with averages measured from real songs.
- **`--ref song.wav`** measures a real song you want to sound like. Real data
  beats an estimate, so `--ref` wins when both are given.

Tonal balance is compared as a *shape* (each band relative to the whole
spectrum), so a quiet unmastered mix can be compared with a loud master.

## Example output

```
stem                  role       LUFS  TP dB   PLR  corr <100Hz
----------------------------------------------------------------
Night Drive_808       bass      -18.4   -6.1  12.3 +0.98   100%
Night Drive_Clap      snare      -6.3   +6.2  12.5 +1.00     0%
Night Drive_Keys      melody    -16.4   -9.1   7.3 +1.00    43%
Night Drive_Kick      kick      -15.3   -1.1  14.2 +1.00    75%
Night Drive_Master    master     -7.6   +6.2  13.8 +1.00    49%

Findings
  [FIX  ] Night Drive_Clap: Peaks at +0.0 dBFS — the export is probably clipped.
           why: A stem file can't store anything above 0 dBFS, so louder parts were
           flattened (distorted) during export. Pull this insert's fader down a few dB,
           or export 32-bit float.
  [FIX  ] Night Drive_Master: FL's master output is clipping (true peak +6.2 dBTP).
  [CHECK] Night Drive_Keys: 43% of its energy is below 100 Hz.
           why: Below 100 Hz belongs to the kick and 808. Low energy in other stems
           stacks up as mud and steals limiter headroom, making the master quieter...
```

## What the numbers mean

| Measure | What it tells you |
|---|---|
| **LUFS** | Perceived loudness. Audio is filtered to roughly match hearing, then averaged. Spotify, Apple Music and YouTube all turn tracks up or down to a LUFS target, so this is the number "loud" is judged by. |
| **True peak (dBTP)** | The highest point of the *real* waveform a speaker plays, which can be higher than any stored sample. Measured by 4x oversampling. Masters should stay at or below -1 dBTP so streaming encoders don't distort them. |
| **PLR** | Peak-to-loudness ratio: how far peaks jump above the average. High = punchy and dynamic; very low = squashed. |
| **corr** | Left/right correlation. +1 is mono, around 0 is wide, below 0 means parts of the sound cancel when played in mono (phones, club systems, Bluetooth speakers). |
| **<100Hz** | Share of a stem's energy in the sub/bass range. Expected for kick and 808; usually mud anywhere else. |
| **Low-end side vs mid** | How stereo the bass is below 120 Hz. Bass should be mono: stereo bass partly cancels on mono systems. |

## How it works

```
stems folder/zip
   -> load + align (same start, same length, same sample rate)
   -> classify each stem by name (kick, bass, snare, hats, perc, melody, vocal, fx)
   -> analyze each stem + the summed mix
   -> findings with reasons -> report
```

Planned full chain once the phases below land:

```
stems -> align kick/808 -> mono low end -> tame resonances -> dynamic EQ where
stems clash -> balance -> sum -> tonal EQ toward genre profile -> multiband
compression -> 808 harmonics for phones -> clipper -> true-peak limiter
-> loud (-8 LUFS) + streaming (-14 LUFS) masters + phone/car/club previews
```

## Roadmap

| Phase | What | Status |
|---|---|---|
| 0 | Test whether Waves plugins load from Python (`tools/waves_spike.py`) | hosting works; limiter test pending |
| 1 | Load, classify, analyze, text report (`analyze` command) | done |
| 2 | Genre profiles (trap, afrobeats, R&B, drill) + `--ref track.wav` | done |
| 3 | Basic master: tonal EQ + limiter, loud and streaming versions (`run` command) | done |
| 4 | HTML report with spectrum and loudness graphs | next |
| 5 | Mix engine: mono low end, kick/808 alignment, resonance removal, dynamic EQ for clashing stems, level balance | |
| 6 | Pro loudness chain: multiband compression, clipper, true-peak limiter, auto-tuning | |
| 7 | Translation: 808 harmonics so bass is audible on phones, phone/car/club previews | |
| 8 | `learn` command: build genre profiles from a folder of commercial songs | |
| 9 | Optional Waves plugins in the chain (if phase 0 passes) | |

## Waves check (phase 0)

Waves plugins live inside one "WaveShell" file instead of one file per plugin.
This script checks that Python can open it and run audio through a plugin:

```powershell
uv run --with pedalboard python tools/waves_spike.py
```

## Project layout

```
src/beatmaster/
  cli.py            master-beat command
  io.py             load a folder/zip of stems, validate, align
  classify.py       filename -> role, with FL project-name prefix stripping
  analyze.py        loudness, peaks, tonal balance, stereo measurements
  profiles.py       genre presets, reference songs, tonal comparison
  presets/*.toml    genre preset recipes
  dsp/loudness.py   LUFS (via pyloudnorm), loudness over time, true peak
  findings.py       measurements -> advice with reasons
  master/tonal.py   linear-phase EQ toward the profile's tonal shape
  master/limiter.py look-ahead true-peak limiter
  master/chain.py   EQ -> limiter, loudness targeting, loud + streaming versions
  report/text.py    text report
tests/              synthetic signals with known correct answers
tools/              one-off scripts (Waves check)
```

## Development

```bash
uv run pytest
```

Tests use generated signals whose answers are known in advance (a full-scale
1 kHz sine must read ~0 LUFS; a sine sampled off its crest must show a true
peak above its sample peak), so a failing test means the measurement is wrong,
not just different.

Your audio never goes in the repo: `.wav`, `.flac`, `.aif` and `.zip` files
are git-ignored.
