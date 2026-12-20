"""
06a: find photons and high-energy events (HEEs) in calibrated
timestreams with an iterative optimal filter, check the thresholds in
a window, and save one result per timestream (photons/<name>). No CRS
needed.

Usage:
    python 6a_find_photons.py --device deviceA
    python 6a_find_photons.py --device deviceA --continue
    python 6a_find_photons.py --device deviceA --reference dark --reuse filter
    python 6a_find_photons.py --device deviceA --refit-tau
    python 6a_find_photons.py --device deviceA --skip-saved
    python 6a_find_photons.py --device deviceA --phased
"""
import argparse
import dataclasses
import os
import numpy as np
from citkid import daq_layout as dl
from citkid.pipeline import photon_finder as pf
from citkid.pipeline.report import RATE_FLAG_PER_S
from citkid.signal.photons import DetectionSettings
from citkid.qt_compat import set_theme

################################################################################
################################### Settings ###################################
################################################################################
from settings import DATA_DIR, COOLDOWN, DEVICE, SUFFIX, MEMORY_GB, \
    N_WORKERS, LIGHT_MODE

# Timestreams
CALIBRATION_NAME = None
# index as listed or run name: result name (None: named after the run)
TIMESTREAMS = {
}
REFERENCE_NAME = None
REUSE = 'settings'
INTERACTIVE = True
TONES_BEFORE_WINDOW = None
WINDOW_FIRST_ONLY = False
PHASED = False

# Pulse finding
INIT_NSIGMA = 6.
INIT_HMAX = 3.
OF_ITERATIONS = 5
HMIN = 1.
HMAX = 3.2
HMIN_FALSE_FRAC = None
HMIN_AUTO_MAX = 1.6
TEMPLATE_PRE_S = 1.e-3
TEMPLATE_POST_S = 9.e-3
FILTER_POST_S = 1.0e-3
H_WINDOW_FRAC = (0.75, 1.3)
TAU_START_FRAC = 0.15
TAU_SKIP = 2
TAU_FIT_S = None
HIGHPASS_HZ = 10.
DARK_NAME = None
LIT_MIN_RATIO = 3.

# Coincidences and HEEs
COINC_NSIGMA = 4.
COINC_WIN = 2
HEE_MIN_MULT = 3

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
        description = 'Find photons in timestreams.')
    p.add_argument('--data-dir', default = DATA_DIR)
    p.add_argument('--cooldown', default = COOLDOWN)
    p.add_argument('--device', default = DEVICE)
    p.add_argument('--suffix', default = SUFFIX,
                   help = 'store name suffix: <device>_<suffix>.zarr '
                   '(blank: <device>.zarr)')
    p.add_argument('--store', default = None,
                   help = 'store path (instead of data dir/cooldown/device)')
    p.add_argument('--cal', default = CALIBRATION_NAME,
                   help = 'calibration to use when a sweep has several, by '
                   "name or index (default: each timestream's own)")
    p.add_argument('--reference', default = REFERENCE_NAME,
                   help = 'saved result to reuse (its name)')
    p.add_argument('--reuse', choices = pf.REUSE_OPTIONS, default = REUSE,
                   help = 'what to take from the reference')
    p.add_argument('--continue', dest = 'cont', action = 'store_true',
                   default = False,
                   help = "go on from each timestream's saved result in "
                   'the window')
    p.add_argument('--overwrite', action = 'store_true',
                   default = False,
                   help = "replace a timestream's saved result without "
                   'asking')
    p.add_argument('--phased', action = 'store_true', default = PHASED,
                   help = 'detect every timestream first, then open the '
                   'windows one after another, then finish them all')
    p.add_argument('--skip-saved', action = 'store_true', default = False,
                   help = 'skip every timestream with a saved result '
                   'without asking (go on where a run left off)')
    p.add_argument('--refit-tau', action = 'store_true',
                   help = "only fit the decay times of each timestream's "
                   'saved result again with TAU_SKIP and TAU_FIT_S')
    p.add_argument('--no-gui', action = 'store_true',
                   help = 'skip the threshold window')
    p.add_argument('--notes', default = NOTES,
                   help = 'notes saved with the data (quote multi-line text)')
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

def detection_settings():
    """
    Return the detection settings from the settings above.

    Returns:
    settings (DetectionSettings): the settings (the thresholds are given
        separately, by ``Thresholds``).
    """
    return DetectionSettings(
        template_pre_s = TEMPLATE_PRE_S, template_post_s = TEMPLATE_POST_S,
        filter_post_s = FILTER_POST_S,
        highpass_hz = HIGHPASS_HZ, init_nsigma = INIT_NSIGMA,
        init_hmax = INIT_HMAX, of_iterations = OF_ITERATIONS, hmin = HMIN,
        hmax = HMAX, hmin_false_frac = HMIN_FALSE_FRAC,
        hmin_auto_max = HMIN_AUTO_MAX, coinc_nsigma = COINC_NSIGMA,
        tau_skip = TAU_SKIP, tau_fit_s = TAU_FIT_S,
        tau_start_frac = TAU_START_FRAC,
        h_window_frac = None if H_WINDOW_FRAC is None
        else tuple(float(f) for f in H_WINDOW_FRAC))

def find_photons(
    ts, data, settings, thresholds, interactive, reference = None,
    results = None, root = None, stage = '', first_tones = None,
    n_workers = 1
):
    """
    Detect one timestream's photons, with the window if asked. With
    ``first_tones`` and the window, only the first tones are detected
    before the window opens; the window runs the others when they are
    selected or when thresholds are applied to all tones, and those
    still not run when it closes are detected with its thresholds.

    Parameters:
    ts (dict): the timestream.
    data (TimestreamData): its detection timestreams.
    settings (DetectionSettings): detection settings.
    thresholds (Thresholds): thresholds (the window may change them).
    interactive (bool): If True, open the threshold window.
    reference (dict or None): res_idx: result whose filter to apply
        (``detect_timestream``). Default None.
    results (dict or None): results to start from (a previous result's,
        ``photon_finder.load_results``) instead of detecting first.
        Default None.
    root (zarr.Group or None): the store root, for the window's tone
        marks. Default None.
    stage (str): the result's path, for the marks. Default ''.
    first_tones (int or None): tones detected before the window opens
        (``TONES_BEFORE_WINDOW``). Default None: all, as without the
        window.
    n_workers (int): processes for the detection
        (``photon_finder.detect_timestream``). Default 1.

    Returns:
    results (dict): row: result or error message.
    thresholds (Thresholds): the thresholds used.
    """
    if results is None:
        rows = None
        if interactive and first_tones is not None:
            rows = [int(r) for r in ts['rows'][:int(first_tones)]]
        results = pf.detect_timestream(ts, data, settings, thresholds,
                                       rows = rows, reference = reference,
                                       n_workers = n_workers)
    if interactive:
        from citkid.pipeline.interactive.photon_thresholds import \
            run_photon_thresholds

        def rerun(rows, th):
            """
            Run the detection again on some tones.

            Parameters:
            rows (list of int): DataSet rows.
            th (Thresholds): thresholds.

            Returns:
            results (dict): row: result or error message.
            """
            return pf.detect_timestream(ts, data, settings, th,
                                        rows = rows, progress = False,
                                        n_workers = n_workers)

        def tone_data(row):
            """
            Return one tone's detection timestream for the data snippet.

            Parameters:
            row (int): DataSet row.

            Returns:
            d (np.array or str): the timestream, or the error message.
            """
            return next(iter(data.get([row])))[1]

        thresholds, results = run_photon_thresholds(
            ts, results, thresholds, rerun, data = tone_data,
            settings = settings,
            title = f"Photon thresholds: {ts['run']} ({ts['name']}), "
            f"tone set {ts['tone_set']}", root = root, stage = stage)
    # The tones the window left not run take its thresholds
    rows = [int(r) for r in ts['rows'] if int(r) not in results]
    if rows:
        print(f'Detecting the {len(rows)} tones not run in the window')
        results.update(pf.detect_timestream(ts, data, settings, thresholds,
                                            rows = rows,
                                            reference = reference,
                                            n_workers = n_workers))
    return results, thresholds

def report(ts, results, summary):
    """
    Print a summary of one timestream's photons.

    Parameters:
    ts (dict): the timestream.
    results (dict): detection results.
    summary (dict): ``finish_timestream`` output.
    """
    ok = [r for r in ts['rows'] if isinstance(results.get(int(r)), dict)]
    n_used = sum(len(summary['used'].get(int(r), [])) for r in ok)
    duration = (ts['stop'] - ts['start']) * ts['dt']
    n_cr = len(summary['hee']['events']['t0'])
    left_out = ts.get('n_uncalibrated', 0)
    print(f"{ts['run']} ({ts['name']}), tone set {ts['tone_set']}: "
          f"{len(ok)} of {len(ts['rows'])} tones detected"
          + (f' ({left_out} uncalibrated left out)' if left_out else '')
          + f', {n_used} photons averaged, {n_cr} HEEs '
          f'({n_cr / duration:.3g}/s)')
    lit = summary.get('lit', {})
    unlit = [int(ts['res_idxs'][k]) for k, r in enumerate(ts['rows'])
             if int(r) in lit and not lit[int(r)]]
    if unlit:
        print(f'  {len(unlit)} tones see no photons (unlit, left out of '
              f'the lifetime summary): res {unlit}')
    rates = np.array([summary.get('rate_ph', {}).get(int(r), np.nan)
                      for r in ok], dtype = float)
    rates = rates[np.isfinite(rates)]
    if len(rates) and np.median(rates) > RATE_FLAG_PER_S:
        print(f'  WARNING: median photon rate {np.median(rates):.3g}/s per '
              f'tone is above {RATE_FLAG_PER_S:g}/s: optical loading '
              'shortens the lifetime, so it is not the small-signal '
              'lifetime')
    for k, r in enumerate(ts['rows']):
        res = results.get(int(r))
        if not isinstance(res, dict):
            print(f"  res {ts['res_idxs'][k]}: failed: {res}")

def reference_for(ref_grp, settings):
    """
    Read a reference result's thresholds and filters.

    Parameters:
    ref_grp (zarr.Group): the reference (``photons/<name>``).
    settings (DetectionSettings): detection settings.

    Returns:
    thresholds (Thresholds): its thresholds.
    filters (dict): res_idx: its filter (``photon_finder.load_reference``).
    """
    return pf.load_reference(ref_grp, settings)

def workers():
    """
    Return the number of detection processes (``N_WORKERS``).

    Returns:
    n (int): at least 1.
    """
    return pf.resolve_workers(N_WORKERS)

def start_one(
    root, name, ts, datasets, settings, results_grp, ref_grp, args,
    interactive
):
    """
    Begin one timestream: decide about its saved result, load its
    timestreams, and detect its photons (from a saved result when
    continuing; with the reference's thresholds or filters when one is
    given; else with the script's thresholds, on the first
    ``TONES_BEFORE_WINDOW`` tones when the window follows at once, on
    every tone when the windows come later).

    Parameters:
    root (zarr.Group): the store root.
    name (str): the result's name.
    ts (dict): the timestream.
    datasets (dict): ``list_all_timestreams`` output.
    settings (DetectionSettings): detection settings.
    results_grp (zarr.Group): the photon results group.
    ref_grp (zarr.Group or None): the reference result.
    args (argparse.Namespace): options from ``parse_args``.
    interactive (bool): If True, the window is in use.

    Returns:
    st (dict or None): the timestream's state for ``review_one`` and
        ``finish_one``: ``name``, ``ts``, ``data``, ``results``,
        ``thresholds``, ``reference``, ``window`` (bool), ``mode``,
        ``continued`` (the saved result, or None); None when skipped.
    """
    DS = datasets[ts['cal']][ts['dataset']]['DS']
    data = pf.TimestreamData(root, ts, DS, settings,
                             max_bytes = MEMORY_GB * 1e9)
    continued = None
    cont = args.cont
    if name in results_grp:
        choice = existing_choice(name, results_grp[name], args, interactive)
        if choice is None:
            print(f'Skipped photons/{name}')
            return None
        cont = choice == 'continue'
    elif cont:
        raise KeyError(f"{ts['run']} tone set {ts['tone_set']} has "
                       f'no saved result photons/{name} to continue')
    stage = f'photons/{name}'
    reference, window = None, interactive
    if cont:
        continued = results_grp[name]
        results, thresholds = continue_from(continued, ts, data, settings)
        marked = pf.apply_tone_marks(root, ts, thresholds, stage)
        mode = f'continued from {stage}'
    elif ref_grp is None:
        thresholds = pf.Thresholds(hmin = HMIN, hmax = HMAX,
                                   init_hmax = INIT_HMAX, tau_skip = TAU_SKIP,
                                   tau_fit_s = TAU_FIT_S,
                                   tau_start_frac = TAU_START_FRAC)
        marked = pf.apply_tone_marks(root, ts, thresholds, stage)
        rows = None
        if window and not args.phased and TONES_BEFORE_WINDOW is not None:
            rows = [int(r) for r in ts['rows'][:int(TONES_BEFORE_WINDOW)]]
        results = pf.detect_timestream(ts, data, settings, thresholds,
                                       rows = rows,
                                       n_workers = workers())
        mode = 'full'
    else:
        thresholds, filters = reference_for(ref_grp, settings)
        # The reference gives the height thresholds; the decay fit is
        # this script's
        thresholds.set_fit_all(TAU_SKIP, TAU_FIT_S, TAU_START_FRAC)
        if args.reuse == 'filter':
            reference = filters
            if any(abs(f['dt'] - ts['dt']) > 1e-12 * ts['dt']
                   for f in filters.values()):
                raise ValueError(
                    f"the reference's filters are for another sample "
                    f"period than {ts['run']}'s: use REUSE = 'settings'")
        marked = pf.apply_tone_marks(root, ts, thresholds, stage)
        results = pf.detect_timestream(ts, data, settings, thresholds,
                                       reference = reference,
                                       n_workers = workers())
        mode = f'{args.reuse} from {ref_grp.path}'
        window = False
    if marked:
        print(f"{len(marked)} tones marked bad in the store's tone marks "
              f'are left out: res {marked}')
    return dict(name = name, ts = ts, data = data, results = results,
                thresholds = thresholds, reference = reference,
                window = window, mode = mode, continued = continued)

def review_one(st, root, settings):
    """
    Open one timestream's threshold window (when it has one) on its
    detection, and detect the tones it left not run.

    Parameters:
    st (dict): ``start_one`` output; its ``results`` and ``thresholds``
        are replaced.
    root (zarr.Group): the store root.
    settings (DetectionSettings): detection settings.
    """
    st['results'], st['thresholds'] = find_photons(
        st['ts'], st['data'], settings, st['thresholds'], st['window'],
        reference = st['reference'], results = st['results'], root = root,
        stage = f"photons/{st['name']}", n_workers = workers())

def finish_one(root, st, settings, results_grp, ref_grp, args):
    """
    Finish one timestream: the mean pulses, coincidences and HEEs, and
    save its result.

    Parameters:
    st (dict): ``start_one`` output after ``review_one``.
    root (zarr.Group): the store root.
    settings (DetectionSettings): detection settings.
    results_grp (zarr.Group): the photon results group.
    ref_grp (zarr.Group or None): the reference result.
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    out (dict): ``results``, ``summary``, ``thresholds``.
    """
    name, ts, data = st['name'], st['ts'], st['data']
    results, thresholds, mode = st['results'], st['thresholds'], st['mode']
    dark, dark_path = None, None
    if DARK_NAME is not None:
        dark_grp = results_grp[str(DARK_NAME)]
        dark, dark_path = pf.dark_rates(dark_grp), dark_grp.path
    summary = pf.finish_timestream(root, ts, data, results, settings,
                                   coinc_win = COINC_WIN,
                                   hee_min_mult = HEE_MIN_MULT,
                                   thresholds = thresholds, dark = dark,
                                   lit_min_ratio = LIT_MIN_RATIO)
    if name in results_grp:
        print(f'Replacing photons/{name}')
    grp = dl.create_group(results_grp, name, 'analysis', overwrite = True)
    pf.save_timestream(grp, ts, results, summary, thresholds, settings,
                       mode, COINC_WIN, HEE_MIN_MULT)
    grp.attrs.update(dl.to_jsonable(dict(
        calibration = ts['cal'],
        reference = None if ref_grp is None else ref_grp.path,
        reuse = None if ref_grp is None else args.reuse,
        continued_from = None if st['continued'] is None else mode[15:],
        dark = dark_path, lit_min_ratio = LIT_MIN_RATIO)))
    save_notes(grp, args.notes)
    report(ts, results, summary)
    st['data'] = None
    return dict(results = results, summary = summary,
                thresholds = thresholds)

def refit_taus(root, named):
    """
    Fit the decay times of the chosen timestreams' saved results again,
    with the script's ``TAU_SKIP`` and ``TAU_FIT_S``.

    Parameters:
    root (zarr.Group): the store root, writable.
    named (list of tuple): (result name, timestream).

    Returns:
    taus (dict): result name: the new decay times (np.array).

    Raises:
    KeyError: if a timestream has no saved result.
    """
    out = {}
    for name, ts in named:
        if name not in pf.list_results(root):
            raise KeyError(f'{ts["run"]} tone set {ts["tone_set"]} has no '
                           f'saved result photons/{name}')
        grp = root[pf.PHOTONS_GROUP][name]
        tau = pf.refit_tau(grp, TAU_SKIP, TAU_FIT_S, TAU_START_FRAC)
        out[name] = tau
        ok = np.isfinite(tau)
        print(f'photons/{name}: {ok.sum()} of {len(tau)} decay times fit '
              f'(median {np.nanmedian(tau) * 1e6 if ok.any() else np.nan:.3g}'
              f' us; skip {TAU_SKIP}, {TAU_FIT_S} s)')
    return out

def continue_from(grp, ts, data, settings):
    """
    Load a timestream's saved result to go on from: its results and
    thresholds, or, for a result without detection detail (an earlier
    version), its thresholds with a fresh detection.

    Parameters:
    grp (zarr.Group): the saved result.
    ts (dict): the timestream.
    data (TimestreamData): its detection timestreams.
    settings (DetectionSettings): detection settings.

    Returns:
    results (dict): row: result or error message.
    thresholds (Thresholds): its thresholds.
    """
    try:
        return pf.load_results(grp, settings)
    except KeyError:
        print(f'{grp.path} holds no detection detail: detecting again with '
              'its thresholds')
        thresholds = pf.load_reference(grp, settings)[0]
        return pf.detect_timestream(ts, data, settings, thresholds,
                                    n_workers = workers()), thresholds

def ask_existing(name, grp):
    """
    Ask, in a popup, what to do with a timestream's saved result.

    Parameters:
    name (str): the result's name.
    grp (zarr.Group): the result.

    Returns:
    choice (str or None): 'continue', 'overwrite', or None to skip.
    """
    from citkid.pipeline.interactive.photon_thresholds import \
        ask_existing_result
    return ask_existing_result(name, pf.describe_result(grp))

def existing_choice(name, grp, args, interactive):
    """
    Decide what to do with a timestream's saved result: continue from it,
    overwrite it, or skip the timestream. ``--skip-saved`` skips it;
    otherwise with the window (and no reference) a popup asks, and
    without the window ``--overwrite`` replaces it and anything else
    skips it.

    Parameters:
    name (str): the result's name.
    grp (zarr.Group): the result.
    args (argparse.Namespace): options from ``parse_args``.
    interactive (bool): If True, the window is in use.

    Returns:
    choice (str or None): 'continue', 'overwrite', or None to skip.
    """
    if args.skip_saved:
        print(f'photons/{name} exists: skipped (--skip-saved)')
        return None
    if args.cont:
        return 'continue'
    if args.overwrite:
        return 'overwrite'
    if interactive and args.reference is None:
        return ask_existing(name, grp)
    print(f'photons/{name} exists: skipped (run with --continue to go on '
          'from it, or --overwrite to replace it)')
    return None

def main(args):
    """
    Find the photons of the chosen timestreams, or list them.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    out (dict or None): result name: dict(``results``, ``summary``,
        ``thresholds``), or None if only listed; with ``--refit-tau``,
        the new decay times per result.
    """
    set_theme(LIGHT_MODE)
    root = dl.open_store(store_path(args), mode = 'a')
    dl.check_store(root)
    timestreams, datasets = pf.list_all_timestreams(root)
    if not timestreams:
        raise KeyError('the store has no calibrated timestreams: run '
                       '5a_calibrate_streams.py (or '
                       '5b_calibrate_streams_pole.py) first')
    print(pf.describe_timestreams(timestreams))
    if not TIMESTREAMS:
        print(pf.describe_results(root))
        print('Set TIMESTREAMS at the top of the script to choose '
              'timestreams.')
        return None
    named = pf.resolve_named(timestreams, TIMESTREAMS,
                             calibration = args.cal, root = root)
    if args.refit_tau:
        return refit_taus(root, named)
    settings = detection_settings()
    ref_grp = None
    if args.reference is not None and not args.cont:
        ref_grp = root[pf.PHOTONS_GROUP][str(args.reference)]
    results_grp = pf.results_group(root)
    interactive = INTERACTIVE and not args.no_gui
    if args.phased and WINDOW_FIRST_ONLY:
        raise ValueError('PHASED (--phased) and WINDOW_FIRST_ONLY do not go '
                         'together: the window of the first timestream '
                         'has to close before the others are detected')
    out = {}
    states = []
    for name, ts in named:
        st = start_one(root, name, ts, datasets, settings, results_grp,
                       ref_grp, args, interactive)
        if st is None:
            continue
        if args.phased:
            # Phase 1 only: the windows and the finish come after every
            # timestream is detected
            st['data'].drop()
            states.append(st)
            continue
        review_one(st, root, settings)
        out[name] = finish_one(root, st, settings, results_grp, ref_grp,
                               args)
        # With the window on the first timestream only, the others
        # take its result as the reference (REUSE)
        if WINDOW_FIRST_ONLY and st['window'] and ref_grp is None:
            ref_grp = results_grp[name]
            print(f'The window opened on photons/{name} only: the '
                  f'other timestreams take its {args.reuse}')
        del st
    if states:
        print(f'Every timestream detected; the windows of the {len(states)} '
              'timestreams open one after another')
        for st in states:
            review_one(st, root, settings)
            st['data'].drop()
        for st in states:
            out[st['name']] = finish_one(root, st, settings, results_grp,
                                         ref_grp, args)
        states.clear()
    print(f"Done: {', '.join(f'photons/{n}' for n in out)}")
    return out

if __name__ == '__main__':
    main(parse_args())
