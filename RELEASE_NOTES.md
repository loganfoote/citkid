# citkid 2.0.0

Acquisition and analysis are organized around a zarr store per device
(`daq_layout`), written by procedure scripts and read by a rewritten
pipeline (`citkid.pipeline`), with a document for each. New analyses:
CNN resonance finding, full-sweep fits, photon and high-energy-event
detection, noise spectra and NEP. The analysis code was reorganized
and several legacy modules were removed, so code written for 1.0 needs
the changes below.

## Breaking changes

Removed, with their replacements:

| 1.0 | 2.0 |
|---|---|
| `citkid.multitone` | `res.fres.update_fres` (`fcal_indices` -> `res_idxs`); the rest has no replacement |
| `citkid.noise` | `citkid.primecam.noise` (legacy, self-contained) |
| `res.gain`, `res.data_io`, `res.plot.plot_circle` / `plot_gain_fit` | `xcal.gain.fit_gain` / `remove_gain`; `primecam.gain`, `primecam.data_io`, `primecam.plot` |
| `res.fitter.fit_nonlinear_iq_pl`, `fit_nonlinear_iq_with_gain` | `primecam.fitter` |
| `res.fitter.fit_iq_circle(z, x0, plotq)` | `xcal.circle.fit_iq_circle(z, mask)` |
| `vna.popt_minimal`, `vna.interactive_peak_finder_legacy`, `vna.peak_finding_legacy` | `vna.fq_finder.run_fq_finder`, `vna.res_finder_manual`, `vna.res_finder_auto` |
| `crs.util.parser_to_zarr` | `crs.util.capture_to_memory`, `capture_to_zarr` |
| `util.combine_figs_*`, `save_figure_to_memory_*` | `primecam.figures` |
| `responsivity.data_io`, `responsivity.plot` | none |

Renamed arguments and signatures:

- `res.funcs.nonlinear_iq`, `nonlinear_iq_for_fitter`, `get_y`: `downward` and `largest` are required, with no default.
- `res.guess.guess_p0_nonlinear_iq` is deprecated; use `guess_p0_pole`.
- `signal.psd.get_psd`: `get_frequencies` -> `return_freqs`.
- `xcal.circle`: `get_spar_sper` `get_freqs` -> `return_freqs`; `cent_rot_s21`, `get_theta_phase_offset` and `xcal.plot.plot_circfit` take `circ_origin`.
- `xcal.corr.calc_cm`, `signal.opt_filt.iterate_of`: `verbose` removed.
- `vna.s21_filt.highpass_filter` -> `highpass_s21`.
- `vna.res_finder_manual.run_res_finder_manual` and `vna.res_finder_auto.run_res_finder_auto` write to a zarr group instead of a file path; class `ResFinder` -> `ManualResFinder`.
- `crs.instrument.CRS`: `__init__` takes `module_idxs`; sweeps take `acq_cfg_grp` (was `dec_grp`); `sweep_full` takes `npoints_per_ch`; `capture_ts` and `stream` lost `batch_size_mb`, `chunk_size_mb`, `delete_parser_data`; `crs.procedures.target_sweep` lost `cable_delay`.
- `responsivity.fitter.fit_responsivity_int`: `return_dataframe` and `plotq` removed.

Pipeline (`citkid.pipeline`, formerly `pipeline_v2`; the 1.0 pipeline is gone):

- Single-version datasets: `LazyAttr` has no run index, `LazyAttrCollection` is removed.
- `DataSet`: `cal_yaml_path` is optional; `write_data`, `save_step_outputs`, `get_param_deps`, `truncate_param` removed; `write_params`, `apply_cal`, `check_cal`, `copy` added.
- `AnalysisRunner.execute_path` and `execute_step` have new arguments (`step_start_idx`, `step_end_idx`, `vectorize`, `save`).
- Templates renamed to `cal_iq`, `cal_ts`, `cal_ts_cal`, `cal_ts_offres`, `analysis_iq`, `analysis_ts`, `analysis_ts_fixed_theta`, `analysis_ts_offres`; `pipeline.migrate.migrate_step_names` updates saved datasets.
- See `documents/pipeline_guide.pdf`.

Dependencies:

- uv is the recommended environment manager (`uv sync`); conda files are legacy.
- Added: `h5py`, `pyyaml`, `psutil`, `rich`, `rocket-fft`, `pillow`. Removed: `emcee`, `corner`, `redis`, `ipywidgets`.
- `torch` is an optional group `cnn` (default in uv); `jupyterlab` and `ipympl` are in the `notebooks` extra, `pytest` in `dev`.

## New

- Procedures (`procedures/`, documents in `documents/procedures/`): VNA screening, tuning, timestreams, stream calibration, photons, high-energy events, noise spectra, NEP and a report site, with a simulated readout for trying them without hardware (`crs.sim`). Steps `6a` to `7` are in development.
- Device store layout (`daq_layout`) and browser (`daq_browser`).
- `vna`: CNN resonance finder (`vna.cnn`, `res_finder_cnn`), full-sweep fit (`full_sweep`, `res.multifit`), matched filter, resonance matcher, sweep import (`sweep_to_zarr`) and export (`vna.report`).
- `signal`: `photons` (optimal-filter photon detection), `hee` (high-energy event tails), `deglitch`.
- `nep`: photon-noise NEP fits and power sweeps (`documents/procedures/nep.pdf`).
- `xcal.reduced_params`, `xcal.tangent`, `res.generator` (simulated S21 and noise), `tone_plan`, `parallel`.
- `pipeline`: interactive windows for IQ and timestream series, photon thresholds, HEE tails, PSD overview and fixed-theta calibration; `check`, `psds`, `sweep_series`, `report`, `site`.
- Notebooks for each analysis in `notebooks/`.
