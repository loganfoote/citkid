---
title: "Getting started with the procedures"
subtitle: "The environment, CRS basics, and 0_crs_init"
---

# Overview

The scripts in `procedures/` take a device from a configured CRS board
to fitted resonances, tuned tones, calibrated timestreams, photons and
noise spectra. The file names give the order:

| Name | Meaning |
|---|---|
| `0_` | Setup, before the first sweep |
| `1_` to `7_` | The steps, in order; each needs the ones before it |
| Letter after the number | A variant of the step: choose one in 3 to 5, run any in 6 |
| `x` after the number | Optional, at that point |
| `8_` | After the report |
| `browse_`, `view_` | Any time |

| Script | What it does | Document |
|---|---|---|
| `0_crs_init.py` | Configures the board (after a power cycle) | this one |
| `0_vna_quick_check.py` | Checks the wiring and the array (optional) | VNA screening |
| `1_vna_sweep.py` | Full VNA sweep | VNA screening |
| `2_find_resonances.py` | Finds and fits the resonances | VNA screening |
| `2x_match_resonances.py` | Matches the resonances to another sweep, e.g. another cooldown or device (optional) | VNA screening |
| `3a_tune.py` | Tone powers and frequencies | Tuning and timestreams |
| `3b_tune_gui.py` | The same with a setup window (instead of 3a) | Tuning and timestreams |
| `4a_stream.py` | Takes timestreams in a window | Tuning and timestreams |
| `4b_stream_batch.py` | Takes timestreams without a window (instead of 4a) | Tuning and timestreams |
| `4c_ts_series.py` | Timestreams at each point of an external parameter (blackbody power, temperature) | Tuning and timestreams |
| `5a_calibrate_streams.py` | Calibrates the timestreams | Tuning and timestreams |
| `5b_calibrate_streams_pole.py` | Pole-inversion calibration (instead of 5a) | Tuning and timestreams |
| `5c_calibrate_streams_fixed_theta.py` | 5a with the x calibration over a fixed theta band (instead of 5a) | Tuning and timestreams |
| `6a_find_photons.py` | Photons and high-energy events (HEEs) | Timestream analysis (in development) |
| `6b_hee.py` | Lifetimes from HEEs | Timestream analysis (in development) |
| `6c_psds.py` | Noise spectra | Timestream analysis (in development) |
| `6d_nep.py` | NEP from a blackbody series (instead of 5 and 6c) | NEP (in development) |
| `6e_nep_photons.py` | NEP from the single-photon pulse-height histograms (after 6a) | NEP (in development) |
| `6x_analysis_template.py` | A starting point for an analysis of your own (optional) | Timestream analysis |
| `7_report_site.py` | Browsable pages of every device | Report (in development) |
| `8_export_s21_h5.py` | A sweep and its fitted resonances as a shared result file | VNA screening |
| `8_archive_store.py` | Zips a finished store, read-only | this one |
| `browse_store.py` | Looks around the store, edits notes | this one |
| `view_vna.py` | Shows a saved VNA sweep | VNA screening |
| `view_timestreams.py` | Shows saved timestreams | Tuning and timestreams |

Steps 6 and 7 are in development: their settings and saved results may
change between releases.

# The environment

Before running, activate the uv environment (see the citkid README for
installation and `uv sync`):

```text
source .venv/bin/activate      # macOS and Linux
.venv\Scripts\activate         # Windows
```

`uv sync` installs PyTorch for the CNN resonance finder; `uv sync
--no-group cnn` leaves it out.

# Running the scripts

Copy `settings.py` and the scripts into a folder for the run. Set
`settings.py` once: it holds what every script shares, and each script
imports it from its own folder. Set the rest of a script's settings
block at its top (a comment line names each group of settings), and
run it. Command-line options override a setting for one run; `--help`
lists them.

{{settings:settings.py}}

| Setting | Meaning |
|---|---|
| `SERIAL_NUMBER`, `INTERFACE` | The CRS serial number and the Ethernet interface to it |
| `MODULES` | Modules connected to the device |
| `DATA_DIR`, `COOLDOWN`, `DEVICE` | The device store: `<DATA_DIR>/<COOLDOWN>/<DEVICE>.zarr` (`--store` gives a path instead) |
| `SUFFIX` | Names the store `<DEVICE>_<SUFFIX>.zarr` (`''`: no suffix) |
| `SETUP` | The readout chain and the stage temperature, as text: `fridge_ch`, `dac_attenuation`, `dac_filters`, `adc_filters`, `warm_amps`, `temperature` (e.g. `'125 mK'`). Saved with the store and with every VNA sweep, tuning and timestream run, so change it when the chain changes; the report marks the items whose chain differs from the store's |
| `MEMORY_GB` | Timestreams kept in memory by the analysis scripts, GB |
| `N_WORKERS` | Processes (or threads) the analysis scripts use side by side: the photon detection and HEE tail fits per tone, the spectra of a write, the report's resonator pages (`None`: up to 4, by the cores; `1`: one at a time) |
| `LIGHT_MODE` | `True`: white plots with black text in every window, for screens where the dark plots lack contrast |

Every script also has `NOTES`, text saved with the data (`--notes`).
Every window has the citkid icon; replace `citkid/icon.png` to change
it. On Ubuntu the first window writes
`~/.local/share/applications/citkid.desktop`, which the dock reads
the icon from; log out and in once if it keeps showing Python's.

The store holds everything measured and analyzed. Raw data is never
overwritten: a repeated measurement gets the next index (`vna0`, `vna1`,
...). Calibrated timestreams are never saved. A different board or
firmware needs a new store.

- **Several devices**: `0_crs_init.py` configures the whole board; the
  other scripts attach to their own modules, so they can run
  simultaneously on different devices. `4a_stream.py` and
  `4b_stream_batch.py` are the exception: they need the whole board
  while they run, and other scripts stop with an error naming them.
- **Simulated devices**: `simulation/simulate_store.py` makes a store
  with a simulated device (its settings are the only simulation
  settings); `3a_tune.py`, `4a_stream.py` and `4b_stream_batch.py`
  take `--simulate`.

# CRS basics

| Term | Meaning |
|---|---|
| Module | One readout chain (DAC out, ADC in). 8 modules in two analog banks (1-4, 5-8); one bank is active, chosen by `0_crs_init.py` |
| Tone | A frequency `fres` and power `ares` (dBm) written to a module; up to 1024 per module |
| DAC full scale | The DAC's largest output power, always 7 dBm |
| NCO | A module's center frequency; the module reads out a band around it |
| Module bandwidth | 500 MHz (600 MHz with `--extended-bw`, more loss at the edges); a band at one NCO frequency is an NCO window |
| Tone set | The tones written together when they don't all fit the modules' windows; sets are measured one after another |
| Nyquist zones | 100-2500 MHz (zone 1) and 2500-5000 MHz (zone 2); sweeps skip 10 MHz on each side of 2500 MHz |
| Global control | Needed for board-wide settings; `0_crs_init.py`, `4a_stream.py` and `4b_stream_batch.py` take it |

## Decimation stages

Streams are averaged down in decimation stages 0 (fastest) to 6
(slowest); sweeps use stage 6. Sample frequency: 625 MHz / (256 × 64 ×
2^stage).

| Stage | Sample frequency | Sample period | Tones that stream simultaneously |
|----|----------|---------|------------------------------|
| 0 | 38.15 kHz | 26.2 µs | 128, one module |
| 1 | 19.07 kHz | 52.4 µs | 128 per module, up to 2 modules |
| 2 | 9.54 kHz | 105 µs | 1024 on one module, or 128 per module on up to 4 |
| 3 | 4.77 kHz | 210 µs | 1024 per module on up to 2, or 128 per module on up to 4 |
| 4-6 | 2.38 kHz, 1.19 kHz, 596 Hz | 419 µs, 839 µs, 1.68 ms | 1024 per module on up to 4 modules |

Tones beyond the limit stream in sequential groups with the same NCO
frequencies.

# 0_crs_init.py: configure the board

Sets the clock source, the analog bank, the DAC full scale (7 dBm), the
module bandwidth and the decimation stage (6), then exits; the board
keeps them. Run it before the other scripts and after a power cycle, not
while another script is measuring.

## Settings

{{settings:0_crs_init.py}}

| Setting | Meaning |
|---|---|
| `CLOCK_SOURCE` | `'VCXO'` (internal) or `'SMA'` (external 10 MHz) |
| `ANALOG_BANK_HIGH` | `False`: modules 1-4; `True`: modules 5-8 |
| `EXTENDED_BW` | `True`: 600 MHz module bandwidth |

## Command line

`--clock SMA`, `--bank-high`, `--extended-bw`.

# browse_store.py: look around a store

Opens a store read-only (another script can keep writing; **F5**
rereads). The left side lists what the procedures made, one tab per
kind, each a table filtered by typing; the last tab, **Store**, is the
store's own tree of groups and arrays for when the layout matters. The
right side is about the item selected in any of them:

| Right tab | Shows |
|---|---|
| Summary | What the item is and when it was made, its notes, what it was made from and what depends on it (links that select those items); Open in store tree, Reveal folder, Rename... |
| Attributes | Its attributes as saved; for an array, its shape, dtype, chunks and first values |
| Tone marks | Every bad mark and note on a tone; Clear mark, Make global and Make local act on the selected bad mark |
| Notes | The notes of the store and of every item; select a row and edit below (saved when you move on); under them the item's warning, shown in a red box on the report for what the reader must not miss; Rename... |

| Left tab | Lists |
|---|---|
| VNA sweeps, Resonators, Resonance matches, Tunings, Calibration sweeps | What the VNA and tuning scripts made |
| Runs | Every timestream run (name, notes, stage, length, tone set, calibration, tuning, chunks) |
| Stream calibrations, Photons, HEEs, Spectra, NEP | The analyses |
| Store | The tree; expand a group to read its contents |

A kind the store has none of has no tab.

**Rename...** changes the name of a tuning, run, PSD group, NEP sweep
or photon or HEE result (references follow). Nothing in the browser
deletes data: raw data is never overwritten or removed, and an item
to be left out of a report is unchecked in the Report column instead.
Double-click an item, or **Open in store tree**, to see its group;
**Reveal folder** opens its directory in the file browser; a right-click
offers the same. **H** shows the help. **Open** (Ctrl+O) chooses another
store; `--pick` starts with the dialog; `--runs` prints the runs instead
of opening the window.

## Settings

{{settings:browse_store.py}}

| Setting | Meaning |
|---|---|
| `PICK` | Choose the store in a file dialog |

# 8_archive_store.py: zip a finished store

Writes the store as one uncompressed zip, which every script and the
browser open read-only without unpacking. The store is left in place.

## Command line

`--zip <path>` (default: beside the store).
