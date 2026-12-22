---
title: "VNA screening"
subtitle: "0_vna_quick_check, 1_vna_sweep, view_vna, 2_find_resonances, 2x_match_resonances"
---

# Overview

Full VNA sweeps of a device with the CRS, then the resonances found and
fitted. Configure the board with `0_crs_init.py` first (see "Getting
started").

| Script | When | What it does | Saves |
|---|---|---|---|
| `0_vna_quick_check.py` | Any time | Quick sweeps in a window | A CSV, if asked |
| `1_vna_sweep.py` | Once per device or setup | Full VNA sweep | `vna{k}` |
| `view_vna.py` | After a sweep | Shows a saved sweep | Nothing |
| `2_find_resonances.py` | After each sweep | Finds, checks and fits the resonances | `full_sweep_fit`, `resonators{k}` |
| `2x_match_resonances.py` | Optional, after `2_find_resonances.py` on both sweeps | Matches the resonances to those of another sweep (another cooldown, device or sweep) | `res_match{m}` |
| `8_export_s21_h5.py` | After `2_find_resonances.py` | The sweep and its fitted resonances as a shared result file | `s21_<device>.h5`, `.png` |

```text
<device>.zarr/
  vna{k}/            full VNA sweep (raw); crs_config/, fres_auto,
                     fres_flagged, fres_manual, res_finder_auto/,
                     full_sweep_fit/
  resonators{k}/     resonator list from vna{k}, used for tuning
  res_match{m}/      resonances of a vna{k} matched to another sweep's
```

# 0_vna_quick_check.py: quick look at a device

A window for checking the wiring, the power and the resonances before
the full sweep. Nothing is saved to the store; Save data writes the last
sweep as a CSV (`f`, `i`, `q`).

| Control | Effect |
|---|---|
| Modules | The device's modules (`1 2` for a splitter); Sweep connects to them |
| Nyquist zone | 1, 2 or both, or a range by hand (From, To) |
| Resolution | Points per linewidth at the expected median Qr: df/f = 1 / (Qr × points) |
| Plan | Points, bands, passes and sweep time |
| Sweep (Ctrl+R) | Takes the sweep and plots \|S21\| and phase |
| Cancel (Esc) | Stops the sweep and clears the tones |
| R | Rescales the plots (drag to pan, scroll to zoom) |

Don't check a module another script is sweeping or streaming. `--no-gui`
takes one sweep and saves it with `--csv`.

## Settings

{{settings:0_vna_quick_check.py}}

| Setting | Meaning |
|---|---|
| `NYQUIST` | `'1'` (100-2500 MHz), `'2'` (2500-5000 MHz), `'both'` |
| `AMPLITUDE` | Tone power, dBm |
| `QR_MEDIAN`, `PTS_PER_LW` | Expected median Qr and points per linewidth there |
| `NSAMPS` | Samples averaged per point |

## Command line

`--modules`, `--nyquist`, `--no-gui --csv file.csv`.

# 1_vna_sweep.py: full VNA sweep

Takes a full sweep of one device and saves it as the next `vna{k}`
(creating the store if needed).

- Geometric spacing, df/f = 1 / (`QR_MEDIAN` × `PTS_PER_LW`); 25 points
  per linewidth at Qr = 2e4 suits the finders and the fitter.
- The range is divided into bands of at most the module bandwidth and
  1024 channels, measured in passes, in parallel over the modules.
- `VIEW` (`--view`) opens the sweep in the view window when done.

## Settings

{{settings:1_vna_sweep.py}}

| Setting | Meaning |
|---|---|
| `NYQUIST` | `'1'` (100-2500 MHz), `'2'` (2500-5000 MHz), `'both'` |
| `AMPLITUDE` | Tone power, dBm |
| `QR_MEDIAN`, `PTS_PER_LW` | Expected median Qr and points per linewidth there |
| `NSAMPS` | Samples averaged per point |
| `VIEW` | Open the sweep in a window when done |

## Command line

`--modules`, `--nyquist`, `--view` / `--no-view`.

# view_vna.py: look at a saved sweep

Shows `vna{k}` (the latest, or `--vna k`): \|S21\| in dB and the phase
against frequency, with the band edges and the sweep's settings. Drag to
pan, scroll to zoom, **R** rescales, **Unwrap phase** toggles the phase
ramp. No CRS needed.

## Settings

{{settings:view_vna.py}}

| Setting | Meaning |
|---|---|
| `VNA` | Sweep index (`None`: the latest) |

## Command line

`--vna k`.

# 2_find_resonances.py: find and fit the resonances

Runs on the latest sweep (or `--sweep k`), without the CRS:

| Step | What it does | Saves |
|---|---|---|
| find | The CNN finder (default; needs PyTorch) or the interactive automatic finder (`--finder auto`) | `fres_auto`, `res_finder_auto/` |
| manual | Check and edit the list in the manual finder window (`--no-manual` skips it). With the CNN, the resonances it is unsure of (weak ones rescued on a modest dip, frequency-only dips, the survivor of a close pair) are red bands; F / D jump between them | `fres_manual` |
| fit | Fits every resonance (double resonances together) and the gain, and prints a summary | `full_sweep_fit` |
| resonators | The list for tuning, in ascending frequency: fitted fr, Qr where reliable, span factors Qr / `SPAN_LW`, dip depths | `resonators{k}` |

Steps already done are skipped; `--redo <step>` repeats it and those
after it. A list a tuning uses is never replaced: take a new sweep.

## Which fitted parameters are reliable

| Fit result | fr | Qi | Qc, phi (and Qr, amp) |
|---|---|---|---|
| Good fit | yes | yes | yes |
| Overlap with a neighbor | yes | yes | no |
| Poor fit, distorted, or beyond bifurcation | yes | no | no |
| Failed fit | no | no | no |

Saved as `valid_fr`, `valid_Qi`, `valid_Qc`, `valid_phi`. Where the fit
failed, fr is the finder's frequency.

## Settings

{{settings:2_find_resonances.py}}

| Setting | Meaning |
|---|---|
| `FINDER` | `'cnn'` (needs PyTorch) or `'auto'` (interactive) |
| `FMIN`, `FMAX` | Look for resonances in this range only, Hz (`None`: the whole sweep) |
| `SPAN_LW` | Target sweep span, linewidths (`qres = Qr / SPAN_LW`) |

## Command line

`--sweep k`, `--finder auto`, `--no-manual`, `--redo <step>`.

# 2x_match_resonances.py: match resonances between two sweeps

Optional. Pairs the resonances of a sweep of this store (DS1, the latest
or `--sweep k`) with those of another sweep (DS2), in the resonance
matcher window, without the CRS.

- DS2 is the latest sweep of the other store, or `--other-sweep m`. The
  other store is this one with `OTHER_COOLDOWN`, `OTHER_DEVICE` or
  `OTHER_SUFFIX` changed, or `--other-store` (a directory or zip). With
  none of them, DS2 is another sweep of this store.
- Both sweeps need their resonator lists (`2_find_resonances.py`); the
  resonances keep the lists' `res_idxs`.
- The match is saved in this store only, as `res_match{m}`; the other
  store is never written. Running again on the same two sweeps offers
  to load the saved match or start over.
- Closing the window saves; H in the window lists the controls.

| Saved in `res_match{m}` | Meaning |
|---|---|
| `fres1`, `res_idx1`, `group_ids1` | DS1 resonances and the group each belongs to |
| `fres2`, `res_idx2`, `group_ids2` | DS2 resonances and the group each belongs to |
| `ambiguous_groups` | Groups marked ambiguous (every group with more than one resonance on a side) |
| attributes | `sweep`, `resonators`, `other_store` (blank: this store), `other_device`, `other_cooldown`, `other_sweep` |

A group links the resonances that are the same resonator; a group with
nothing on one side is a resonance seen in one sweep only. Resonances
added in the window get new `res_idxs` from 2000 up, not in either list.

## Settings

{{settings:2x_match_resonances.py}}

| Setting | Meaning |
|---|---|
| `SWEEP` | DS1 sweep index in this store (`None`: the latest) |
| `OTHER_COOLDOWN`, `OTHER_DEVICE`, `OTHER_SUFFIX` | The other store (`None`: as this store) |
| `OTHER_SWEEP` | DS2 sweep index (`None`: the latest, other than `SWEEP` in the same store) |
| `INIT_MATCH` | First pairing: `'sorted'` (frequency order) or `'nearest'` (nearest frequency, after `DS2_F_OFFSET`) |
| `APPLY_FILTER` | Start with the highpass filter on |
| `DS2_F_OFFSET` | Display shift of DS2, Hz (`None`: the saved one, or 0) |

## Command line

`--other-cooldown`, `--other-store`, `--sweep k`, `--other-sweep m`.

# 8_export_s21_h5.py: the sweep as a shared result file

Writes one sweep with fitted resonators as `s21_<device>.h5` (the
gain-removed sweep `f`, `i`, `q`; `fr`, `Qi`, `Qc`, `phi`; `mask_reason`
says why a parameter is NaN) and a plot `s21_<device>.png`. The store,
the output folder and, with several fitted sweeps, the sweep are chosen
in dialogs. `--readme` also writes a `README.txt` describing the file.

A sweep taken without the CRS (another VNA, an old file) can be
converted to a store with `citkid.vna.sweep_to_zarr` (see its
docstring); `2_find_resonances.py` and this script then run on it.

## Command line

`--store <path>`, `--out <folder>`, `--vna k`, `--no-plot`, `--readme`,
`--no-gui`.

# Trying it on simulated data

`simulation/simulate_store.py` makes a store with a VNA sweep of a
simulated device and its true parameters. `2_find_resonances.py
--store ...` then runs on it as on real data, and `3a_tune.py`,
`4a_stream.py` and `4b_stream_batch.py` take `--simulate`.
`citkid.vna.simulate.compare_to_truth` compares the fits with the
truth. The simulation settings live only here, not in the scripts.

## Settings

{{settings:simulation/simulate_store.py}}

| Setting | Meaning |
|---|---|
| `STORE` | Path of the new store |
| `SEED` | Random seed of the simulated device, gain and noise (the same seed gives the same store) |
| `NYQUIST`, `AMPLITUDE`, `QR_MEDIAN`, `PTS_PER_LW`, `NSAMPS` | As in `1_vna_sweep.py` |
| `SNR_DB` | S/N per quadrature at -55 dBm with 100 samples |
| `PULSES` | `None`, or a dict of photon pulses and HEEs in the device's streams: `rate` (photons per tone, Hz), `x` (shift), `tau` (s), `hee_rate` (Hz), `hee_x`, `hee_spread`; keys left out take the defaults |
