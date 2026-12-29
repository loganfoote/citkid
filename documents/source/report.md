---
title: "Report"
subtitle: "7_report_site"
---

# Overview

The pages of every device: what was taken, the figures and the
results of the analyses, one page per resonator. Notes written in
the store browser (`browse_store.py`) appear on the pages.

| Script | What it does | Saves |
|---|---|---|
| `7_report_site.py` | Browsable pages of every device: what was taken, the figures, one page per resonator | Files in a folder |

# 7_report_site.py: browsable pages

Builds a static site (plain HTML, opens from the drive): one page per
device store, from the results in the store, and a top page of every
device built so far with the store's notes and its reduced numbers:
tuned tones of the resonances found (yield), their frequency range,
and the 1st to 99th percentile of the photon and HEE lifetimes and
of Sxx at 10 Hz. Each run builds one store (`STORE`, `--store`, or
a dialog). A dialog first asks who did the work (initials for the
DAQ and the analysis, e.g. `AB + CD DAQ, AB analysis`); it is
saved in the store, offered again next time, shown at the top of
the device page and in the top page's `work_by` column. The store
browser then opens on its Notes tab: edit the
notes of any item, uncheck its **Report** box to leave it out of the
report (the page then shows one line saying what it is, with its
notes; the choice is kept in the store), or **Attach file...** to
copy a file (a photo, a plot, a PDF) into the site next to that
item, linked from the page and never put in the store (**Remove
file...** takes one away again); close the browser to build. A report that exists is not replaced
without asking: a popup offers to keep the attached files and
`notes.md` (rebuilding the pages), to overwrite everything, or to stop;
without the window, `--update` or `--overwrite` decide. Only reduced
results are copied; timestreams and pulses stay in the store, which
every item names by path.

| Page | Contents |
|---|---|
| `index.php` | The top page, filled by the web server from the device folders present: wafer, die, store suffix, who did the work, the store's notes, the resonators found, the frequency schedule (range of the resonances found to 1 MHz, with the outliers below and above counted), the photon and HEE lifetimes and Sxx at 10 Hz (1st to 99th percentile, count), and when the report was generated; type under a heading to filter, click one to sort. Each device's row is saved in its `manifest.json` when its report is built, so nothing is computed on the server |
| `<cooldown>/<device>/index.html` | The setup of the first measurement (the readout chain, the CRS and its modules) as a table at the top; each sweep and tuning lists what differs from it, and the What was taken table notes the differences for the runs. What was taken (sweeps, tunings, calibration sweeps, runs with their settings, calibrations, results), with notes and store paths; the VNA, tuning (chosen powers), stream calibration (the IQ fits, with `FIT_IQ`), photon, HEE and noise figures (every version in a dropdown, latest first, with its notes); a sortable table of the resonators; the tone marks |
| `<cooldown>/<device>/res/res<r>.html` | One per resonator: its IQ loop at the chosen power, calibration sweep, mean photon and HEE pulses, and spectra; its numbers from every step and result |
| `<cooldown>/<device>/figures/`, `data/` | The figures (PNG) and tables (CSV) |
| `<cooldown>/<device>/notes.md` | Written by hand; shown at the top of the device page and never overwritten |
| warnings | The `warning` attribute of the store (a red box at the top of the device page) or of an item (a red box above its notes), set in the store browser's Notes tab under the notes: for what the reader must not miss, apart from the notes. A stream calibration made with 5a or 5c, or marked compressed, also gets a red box. So does each photon, HEE, NEP-from-photons and noise result made from that calibration. Only a compressed calibration also warns at the top of the page |
| `<cooldown>/<device>/attachments/` | Files attached in the store browser, by item, linked from the page |
| `<cooldown>/<device>/comments.json` | Comments added on the served site (a form at the top of the device page, name and text; each comment has edit and delete links); the top page shows their count and the latest one. Never written by the build, kept on overwrite |

## Resonance matches

A resonance match (`res_match{m}`, from `2x_match_resonances.py`) gets
its own section after the VNA sweeps, one version per match, newest
first:

- **Text:** how many resonances matched one to one (and what share of
  each sweep that is), how many groups were 2:1, 1:2 or other, how many
  were only in one sweep, how many were flagged ambiguous, the
  matcher's frequency offset, and the medians and 16–84% ranges of the
  frequency shift and of the Qi and Qc ratios.
- **Changes figure:** the fractional frequency shift df/f and the Qi and
  Qc ratios (this sweep over the other) of the one-to-one pairs against
  frequency, with their histograms. A bottom strip shows the
  resonances not matched one to one.
- **Quality figure:** Qi and Qc of this sweep against the other, and
  how far each change is from zero in units of the two fits' errors
  (the pull), next to what fit noise alone would give.
- **Files:** a CSV with one row per resonance, and a link to the other
  device's page when the site has it.

The other store is opened from its saved path. If that fails, it is
looked for under the same name in the other cooldown's folder beside
this store. If neither works, the other sweep's fit values are blank.

The section has no table. For a match made on the resonator list the
tunings use, each resonator's match is in the resonator table instead
(`match`, `matched_with` (the other sweep's res_idx), `df_f`,
`Qi_ratio`, `Qc_ratio`, from the newest such match). Each resonator's
page has a Resonance match table, with both sweeps' fr, Qi and Qc.

Each section of the device page folds (click its heading); the
resonator and tone-mark tables start folded, with a filter box. A
device folder is self-contained: copy it into the served site's
`<cooldown>` folder and the top page lists it on the next visit.

## Serving the site

The site is served from the NAS (QNAP Web Server, PHP on), from the
`Web/reports` folder, at `http://<nas>/reports/`.

| Step | What to do |
|---|---|
| Top page | Run `7_report_site.py --index-only` once and copy `index.php` and `comments.php` into `Web/reports`; do not copy an `index.html` there |
| Comments | The web server must be able to write in `Web/reports` (over SSH: `chmod -R a+rwX /share/Web/reports`); without it the form answers "cannot write" |
| Devices | Build locally (`REPORT_DIR`) and copy the `<cooldown>/<device>` folder into `Web/reports/<cooldown>/`, or mount the NAS and set `REPORT_DIR` to `//<nas>/Web/reports` to build there |
| Password | `.htaccess` in `Web/reports` with `AuthType Basic`, `AuthName`, `AuthUserFile /share/Web/reports/.htpasswd`, `Require valid-user`; `.htpasswd` holds one line `reports:<hash>` (`openssl passwd -apr1`) |
| Locally | Open a device's `<cooldown>/<device>/index.html` from the drive; the top page needs the server |

Notes come from the store: the `notes` of the store itself, the VNA
sweep, tuning, runs and results, set when they are taken or later in
the store browser's Notes tab.

## Settings

{{settings:7_report_site.py}}

| Setting | Meaning |
|---|---|
| `REPORT_DIR` | The report site folder; the device's pages go in `<REPORT_DIR>/<cooldown>/<device>` (`--out` gives another folder for one run) |
| `STORE` | The store; `None`: a dialog |
| `WORK_BY` | Who did the work, e.g. `'AB DAQ + analysis'`; `None`: the dialog, offering the store's saved value (`--by` gives it for one run) |
| `RES_PAGES` | One page per resonator (about 100 kB each) |
| `NEP_PHOTONS` | Show the NEP-from-photons results (`6e_nep_photons.py`) on the device page (`--nep-photons` for one run); `False`: left off, even when the store holds them |
| `SXX_RUN` | The timestream run whose spectra give the Sxx and s-factor values of the resonator table and the top page, e.g. `'dark'`; `None`: the latest spectra of each tone, whatever the run (on a power sweep that is the last point) |
| `INTERACTIVE` | Open the store browser on its Notes tab first |
| `INDEX` | Also write the top page (`index.php`) after the device; `--index-only` writes it alone and refreshes every device's saved row |

## Command line

`--store path`, `--update`, `--overwrite`, `--no-res-pages`,
`--no-gui`, `--index-only`, `--sxx-run name`. `--by "text" --fill` writes who did
the work into the store and its existing report without
rebuilding the pages (then `--index-only` refreshes the top page).

## Lifetime flags

- A photon result whose median rate near the photon height is above
  1.5 per second per tone is flagged: a red warning opens the Photons
  section and the NEP from photons section of the estimates made from
  it, the result's line says RATE FLAG, and the top page's photon
  lifetime cell says "(rate flag)". Optical loading shortens the
  quasiparticle lifetime, so such a lifetime, and an NEP estimated
  with it, is not the small-signal one.
- Tones saved as unlit by `6a_find_photons.py` (`DARK_NAME`) are left
  out of the lifetime medians and the per-resonator lifetime column.
