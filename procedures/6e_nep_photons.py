"""
06e: NEP from the single-photon pulse-height histograms of a photon
result (6a_find_photons.py): the width of each tone's single-photon
peak and its pulse decay time give the NEP at the photons' wavelength,
scaled to a target wavelength by the pair-breaking efficiencies; check
the histogram fits in a window; save one result per photon result
(nep_photons/<name>). No CRS needed.

Usage:
    python 6e_nep_photons.py --device deviceA
    python 6e_nep_photons.py --device deviceA --continue
    python 6e_nep_photons.py --device deviceA --overwrite --no-gui
"""
import argparse
import os
import numpy as np
from citkid import daq_layout as dl
from citkid.pipeline import nep_photons as npx
from citkid.pipeline import photon_finder as pf
from citkid.qt_compat import set_theme

################################################################################
################################### Settings ###################################
################################################################################
from settings import DATA_DIR, COOLDOWN, DEVICE, SUFFIX, LIGHT_MODE

# photon result name: result name (None: the same name)
PHOTONS = {
}
WAVELENGTH_NM = 1550.
ETA_PB = 0.1
TARGET_WAVELENGTH_UM = 25.
TARGET_ETA_PB = 0.3
INTERACTIVE = True

# Histogram fit
NBINS = 120
FIT_NSIGMA = 2.5
MIN_PULSES = 100

NOTES = """
"""

################################################################################
################################### Script #####################################
################################################################################
def parse_args(argv = None):
    """
    Parse the command-line options (defaults from the settings above).

    Parameters:
    argv (list of str or None): arguments. None (default): sys.argv.

    Returns:
    args (argparse.Namespace): the options.
    """
    p = argparse.ArgumentParser(
        description = 'NEP from single-photon pulse-height histograms.')
    p.add_argument('--data-dir', default = DATA_DIR)
    p.add_argument('--cooldown', default = COOLDOWN)
    p.add_argument('--device', default = DEVICE)
    p.add_argument('--suffix', default = SUFFIX,
                   help = 'store name suffix: <device>_<suffix>.zarr '
                   '(blank: <device>.zarr)')
    p.add_argument('--store', default = None,
                   help = 'store path (instead of data dir/cooldown/device)')
    p.add_argument('--continue', dest = 'cont', action = 'store_true',
                   default = False,
                   help = "go on from each saved result's fits and marks "
                   'in the window')
    p.add_argument('--overwrite', action = 'store_true', default = False,
                   help = 'replace a saved result without asking')
    p.add_argument('--no-gui', action = 'store_true',
                   help = 'skip the window')
    p.add_argument('--notes', default = NOTES,
                   help = 'notes saved with the result (quote multi-line '
                   'text)')
    return p.parse_args(argv)

def save_notes(grp, notes):
    """
    Save notes with a group the script made (attribute 'notes'), if any.

    Parameters:
    grp (zarr.Group): the group.
    notes (str): the notes (``--notes`` or ``NOTES``); blank is not saved.
    """
    if notes and notes.strip():
        grp.attrs['notes'] = notes.strip()

def store_path(args):
    """
    Return the device store's path.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    path (str): ``--store``, or
        ``<data dir>/<cooldown>/<device>[_<suffix>].zarr``.
    """
    if args.store:
        return os.path.expanduser(args.store)
    return dl.store_path(args.data_dir, args.cooldown, args.device,
                         args.suffix)

def nep_settings():
    """
    Return the settings from the settings above.

    Returns:
    settings (NepSettings): the settings.
    """
    return npx.NepSettings(
        wavelength_nm = WAVELENGTH_NM, eta_pb = ETA_PB,
        target_wavelength_um = TARGET_WAVELENGTH_UM,
        target_eta_pb = TARGET_ETA_PB, nbins = NBINS, fit_nsigma = FIT_NSIGMA,
        min_pulses = MIN_PULSES)

def existing_choice(name, grp, args, interactive):
    """
    Decide what to do with a saved result: continue from its fits and
    marks, overwrite it, or skip it. With the window a popup asks;
    otherwise ``--overwrite`` replaces it and anything else skips it.

    Parameters:
    name (str): the result's name.
    grp (zarr.Group): the result.
    args (argparse.Namespace): options from ``parse_args``.
    interactive (bool): If True, the window is in use.

    Returns:
    choice (str or None): 'continue', 'overwrite', or None to skip.
    """
    if args.cont:
        return 'continue'
    if args.overwrite:
        return 'overwrite'
    if interactive:
        from citkid.pipeline.interactive.photon_thresholds import \
            ask_existing_result
        return ask_existing_result(name, npx.describe_result(grp))
    print(f'{npx.GROUP}/{name} exists: skipped (run with --continue to go '
          'on from it, or --overwrite to replace it)')
    return None

def review(photons, heights, ctx, results, fits, settings, root, stage,
           title):
    """
    Open the window on a result's histogram fits.

    Parameters:
    photons (zarr.Group): the photon result.
    heights (dict): ``nep_photons.tone_heights`` output.
    ctx (dict): ``nep_photons.tone_context`` output.
    results (dict): ``nep_photons.analyze_result`` output.
    fits (HistFits): the fit values (changed in place).
    settings (NepSettings): the settings.
    root (zarr.Group): the store root (the tone-marks registry).
    stage (str): the result's path.
    title (str): window title.

    Returns:
    fits (HistFits): the fit values and marks.
    results (dict): the results after the review.
    """
    from citkid.pipeline.interactive.nep_histograms import \
        run_nep_histograms

    def refit(rows, f):
        """
        Fit some tones again with the window's values.

        Parameters:
        rows (list of int): rows.
        f (HistFits): the fit values.

        Returns:
        results (dict): row: result or error message.
        """
        return npx.analyze_result(photons, settings, f, rows = rows,
                                  heights = heights, ctx = ctx)

    return run_nep_histograms(ctx, results, fits, refit, settings,
                              title = title, root = root, stage = stage)

def report(name, results, fits, ctx, settings):
    """
    Print a summary of one result.

    Parameters:
    name (str): the result's name.
    results (dict): ``nep_photons.analyze_result`` output.
    fits (HistFits): the fit values and marks.
    ctx (dict): ``nep_photons.tone_context`` output.
    settings (NepSettings): the settings.
    """
    lines = [('nep_hist_target',
              f'{settings.target_wavelength_um:g} um, histogram'),
             ('nep_noise_target',
              f'{settings.target_wavelength_um:g} um, filter noise')]
    if not npx.same_wavelength(settings.wavelength_nm,
                               settings.target_wavelength_um):
        lines.append(('nep_hist',
                      f'{settings.wavelength_nm:g} nm, histogram'))
    for key, label in lines:
        good, n_bad, n_failed = npx.summary(results, fits, ctx, key)
        if key == 'nep_hist_target':
            print(f'{npx.GROUP}/{name}: {len(good)} tones estimated, '
                  f'{n_bad} fits marked bad, {n_failed} without an estimate')
        if len(good):
            print(f'  NEP at {label}: median {np.median(good):.3g} W/rtHz, '
                  f'10-90% {np.percentile(good, 10):.3g} to '
                  f'{np.percentile(good, 90):.3g}')
    failed = {r: res for r, res in results.items()
              if not isinstance(res, dict)}
    few = [r for r, why in failed.items() if 'fewer than' in str(why)]
    if few:
        print(f'  {len(few)} tones with fewer than {settings.min_pulses} '
              'pulses: no estimate')
    rest = {r: why for r, why in failed.items() if r not in few}
    for r, why in list(rest.items())[:20]:
        print(f"  res {ctx[r]['res_idx']}: {why}")
    if len(rest) > 20:
        print(f'  ... {len(rest) - 20} more')

def main(args):
    """
    Estimate the NEP of the chosen photon results, or list them.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    out (dict or None): result name: dict(``results``, ``fits``), or
        None if only listed.
    """
    set_theme(LIGHT_MODE)
    root = dl.open_store(store_path(args), mode = 'a')
    dl.check_store(root)
    print(pf.describe_results(root))
    print(npx.describe_results(root))
    if not PHOTONS:
        print('Set PHOTONS at the top of the script to choose photon '
              'results.')
        return None
    settings = nep_settings()
    results_grp = npx.results_group(root)
    interactive = INTERACTIVE and not args.no_gui
    out = {}
    for ph_name, name in PHOTONS.items():
        name = str(name or ph_name)
        if ph_name not in pf.list_results(root):
            raise KeyError(f'no photon result photons/{ph_name}: run '
                           '6a_find_photons.py first')
        photons = root[pf.PHOTONS_GROUP][ph_name]
        fits = npx.HistFits(nbins = NBINS, fit_nsigma = FIT_NSIGMA)
        continued = None
        if name in results_grp:
            choice = existing_choice(name, results_grp[name], args,
                                     interactive)
            if choice is None:
                print(f'Skipped {npx.GROUP}/{name}')
                continue
            if choice == 'continue':
                continued = results_grp[name].path
                fits = npx.HistFits.from_dict(
                    results_grp[name].attrs.get('fits', {}))
        stage = f'{npx.GROUP}/{name}'
        # The store's bad marks of this stage count as bad fits
        tuning = pf.timestream_tuning(
            dict(source = dict(group = photons.attrs.get('source', ''))))
        for r, e in dl.bad_tones(root, stage, tuning = tuning).items():
            if not fits.is_bad(r):
                fits.set_bad(r, dl.bad_reason(e))
        ctx = npx.tone_context(photons)
        heights = npx.tone_heights(photons)
        results = npx.analyze_result(photons, settings, fits,
                                     heights = heights, ctx = ctx)
        if interactive:
            fits, results = review(
                photons, heights, ctx, results, fits, settings, root, stage,
                f"NEP from photons: {ph_name} ({photons.attrs.get('name')})")
        if name in results_grp:
            print(f'Replacing {stage}')
        grp = dl.create_group(results_grp, name, 'analysis',
                              overwrite = True)
        npx.save_result(grp, photons, results, fits, settings, ctx)
        grp.attrs.update(dl.to_jsonable(dict(continued_from = continued)))
        save_notes(grp, args.notes)
        report(name, results, fits, ctx, settings)
        out[name] = dict(results = results, fits = fits)
    print(f"Done: {', '.join(f'{npx.GROUP}/{n}' for n in out)}")
    return out

if __name__ == '__main__':
    main(parse_args())
