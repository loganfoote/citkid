"""
07: noise spectra (Sxx) of calibrated timestreams, before and after
common-mode removal, reviewed in an overview window (histograms of Sxx
over the tones; mark tones bad), saved as a set in ts_psd{p}. When the
set exists, a popup offers a new set, computing it again with its saved
review, or overwriting it. With TIMESTREAMS empty, lists the timestreams.
No CRS needed.

Usage:
    python 6c_psds.py --device deviceA --name dark
    python 6c_psds.py --device deviceA --name dark --load --no-gui
    python 6c_psds.py --device deviceA --deglitch photons --photons dark
"""
import argparse
import os
import numpy as np
from citkid import daq_layout as dl
from citkid.pipeline import psds
from citkid.qt_compat import set_theme

################################################################################
################################### Settings ###################################
################################################################################
from settings import DATA_DIR, COOLDOWN, DEVICE, SUFFIX, MEMORY_GB, \
    N_WORKERS, LIGHT_MODE

# Timestreams
CALIBRATION_NAME = None
TIMESTREAMS = [
]
NAME = ''
INTERACTIVE = True

# Spectra
NBINS = 100
FMIN_MULT = 10.
FMAX_DIV = 10.

# Common-mode removal
CN_REMOVE = True
CN_N_COMP = 3
CN_N_ITER = 5
CN_LOWPASS_HZ = None
CN_HIGHPASS_HZ = None
CN_FILTER_ORDER = 2
CN_CHUNKS = 1

# Tones left out
BAD_TONES = []

# Deglitching
DEGLITCH = None
GLITCH_PRE_S = 0.2e-3
GLITCH_POST_S = 2.e-3
GLITCH_SIGN = -1
GLITCH_NSTD = 5.
GLITCH_BASELINE_S = 1.
GLITCH_DISTANCE_S = 1.e-3
GLITCH_ROUNDS = 2
PHOTONS_NAME = None
GLITCH_PULSES = 'hee'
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
        description = 'Noise spectra of calibrated timestreams.')
    p.add_argument('--data-dir', default = DATA_DIR)
    p.add_argument('--cooldown', default = COOLDOWN)
    p.add_argument('--device', default = DEVICE)
    p.add_argument('--suffix', default = SUFFIX,
                   help = 'store name suffix: <device>_<suffix>.zarr '
                   '(blank: <device>.zarr)')
    p.add_argument('--store', default = None,
                   help = 'store path (instead of data dir/cooldown/device)')
    p.add_argument('--deglitch', default = DEGLITCH,
                   choices = [o for o in psds.DEGLITCH_OPTIONS if o],
                   help = 'take out glitches first')
    p.add_argument('--photons', default = PHOTONS_NAME,
                   help = 'photon result whose filters find the pulses '
                   '(the name of a photons/<name>), with --deglitch '
                   'photons')
    p.add_argument('--no-gui', action = 'store_true',
                   help = 'skip the overview window')
    p.add_argument('--new', action = 'store_true',
                   help = 'another set, when one with this name exists')
    p.add_argument('--load', action = 'store_true',
                   help = 'compute the existing set again with its saved '
                   'settings and review, without the window')
    p.add_argument('--overwrite', action = 'store_true',
                   help = 'replace the existing set without asking')
    p.add_argument('--no-cn', action = 'store_true',
                   help = 'keep the common modes')
    p.add_argument('--chunks', type = int, default = CN_CHUNKS,
                   help = 'analyze each tone write in this many chunks of '
                   'nearby frequency, for memory; the common modes are '
                   'found per chunk (default CN_CHUNKS)')
    p.add_argument('--name', default = NAME,
                   help = 'name of this set of spectra')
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

def analysis_settings(args):
    """
    Return the analysis settings from the settings above and the options.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    settings (dict): for ``pipeline.psds.analyze_timestream``.
    """
    return dict(
        nbins = NBINS, fmin_mult = FMIN_MULT, fmax_div = FMAX_DIV,
        cn_remove = CN_REMOVE and not args.no_cn, cn_n_comp = CN_N_COMP,
        cn_n_iter = CN_N_ITER, cn_lowpass_hz = CN_LOWPASS_HZ,
        cn_highpass_hz = CN_HIGHPASS_HZ, cn_filter_order = CN_FILTER_ORDER,
        cn_chunks = max(1, int(getattr(args, 'chunks', CN_CHUNKS) or 1)),
        deglitch = args.deglitch, glitch_pre_s = GLITCH_PRE_S,
        glitch_post_s = GLITCH_POST_S, glitch_sign = GLITCH_SIGN,
        glitch_nstd = GLITCH_NSTD, glitch_baseline_s = GLITCH_BASELINE_S,
        glitch_distance_s = GLITCH_DISTANCE_S, glitch_rounds = GLITCH_ROUNDS,
        glitch_pulses = GLITCH_PULSES, coinc_win = COINC_WIN,
        hee_min_mult = HEE_MIN_MULT, memory_gb = MEMORY_GB,
        n_workers = N_WORKERS,
        photons = args.photons)

def review(items, f_reduced, root, limits = None):
    """
    Open the overview window on the raw spectra of every timestream of
    the run, together.

    Parameters:
    items (list of dict): ``prepare_one`` output with ``raw``.
    f_reduced (np.array): the group's reduced frequencies.
    root (zarr.Group): the store root (the tone-marks registry).
    limits (dict or None): review limits to open with. Default None.

    Returns:
    bad (dict): res_idx: reason, the tones marked bad (every timestream).
    limits (dict): the overview's review limits.
    """
    from citkid.pipeline.interactive.psd_overview import run_psd_overview
    first, others = items[0], items[1:]
    bad = {}
    for it in items:
        bad.update({int(r): v for r, v in it['bad0'].items()})
    labels = ', '.join(f"{it['ts']['run']} ({it['ts']['name']})"
                       for it in items)
    return run_psd_overview(
        first['ts'], first['raw'], f_reduced, bad = bad, root = root,
        stage = first['stage'], limits = dict(limits or {}),
        title = f'Noise spectra: {labels}',
        others = [dict(ts = it['ts'], result = it['raw'], stage = it['stage'])
                  for it in others])

def existing_choice(grp, args, interactive):
    """
    Decide what to do with the saved set a run would make again: a new
    set, compute it again with its saved review, overwrite it, or stop.
    With the window a popup asks; otherwise ``--new``, ``--load`` or
    ``--overwrite`` decide and anything else stops.

    Parameters:
    grp (zarr.Group): the saved set.
    args (argparse.Namespace): options from ``parse_args``.
    interactive (bool): If True, the window is in use.

    Returns:
    choice (str or None): 'new', 'load', 'overwrite', or None to stop.
    """
    if args.new:
        return 'new'
    if args.load:
        return 'load'
    if args.overwrite:
        return 'overwrite'
    if interactive:
        from citkid.pipeline.interactive.psd_overview import \
            ask_existing_psd
        return ask_existing_psd(grp.path, psds.describe_group(grp))
    print(f'{grp.path} exists: skipped (run with --new for another set, '
          '--load to compute it again with its saved review, or '
          '--overwrite to replace it)')
    return None

def report(ts, result, settings, bad = None):
    """
    Print a summary of one timestream's spectra.

    Parameters:
    ts (dict): the timestream.
    result (dict): ``analyze_timestream`` output.
    settings (dict): the settings used.
    bad (dict or None): res_idx: reason, the tones marked bad. Default
        None.
    """
    ok = np.asarray([s == '' for s in result['status']])
    text = (f"{ts['run']} ({ts['name']}), tone set {ts['tone_set']}, "
            f"{ts['cal']}: {ok.sum()} of {len(ok)} tones, "
            f"{len(result['f_binned'])} bins, "
            f"{int(result['valid_reduced'].sum())} reduced frequencies")
    if settings['deglitch']:
        text += f", {int(result['n_glitches'][ok].clip(0).sum())} glitches"
    if settings['cn_remove']:
        text += ', common modes ' + ', '.join(
            f"{w['name']}"
            + ('' if w.get('chunk') is None else f" chunk {w['chunk'] + 1}")
            + f": {w['n_comp']}" for w in result['writes'])
    print(text + (f', {len(bad)} marked bad in the window' if bad else ''))
    for r, s in zip(ts['res_idxs'], result['status']):
        if s:
            print(f'  res {r}: {s}')

def main(args):
    """
    Compute the spectra of the chosen timestreams, or list them.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    out (dict or None): timestream group name: ``analyze_timestream``
        output, or None if only listed.
    """
    set_theme(LIGHT_MODE)
    root = dl.open_store(store_path(args), mode = 'a')
    dl.check_store(root)
    timestreams, datasets = psds.list_timestreams(root)
    print(psds.describe_timestreams(timestreams))
    if not TIMESTREAMS:
        print(psds.describe_results(root))
        print('Set TIMESTREAMS at the top of the script to choose '
              'timestreams.')
        return None
    chosen = psds.select_timestreams(timestreams, TIMESTREAMS,
                                     calibration = CALIBRATION_NAME,
                                     root = root)
    interactive = INTERACTIVE and not args.no_gui
    name = args.name.strip() or None
    existing = psds.matching_group(root, name, list(TIMESTREAMS))
    choice = 'new' if existing is None else \
        existing_choice(existing, args, interactive)
    if choice is None:
        print(f'Skipped {existing.path}')
        return None
    settings = analysis_settings(args)
    photons = args.photons
    saved = {} if existing is None else psds.saved_review(existing)
    if choice == 'load':
        # The saved settings and review, no window
        settings = {**existing.attrs['settings'], 'memory_gb': MEMORY_GB,
                    'n_workers': N_WORKERS}
        photons = settings.get('photons')
        interactive = False
    ref_grp = None
    if settings['deglitch'] == 'photons':
        if photons is None:
            raise ValueError("DEGLITCH = 'photons' needs PHOTONS_NAME (or "
                             '--photons): the name of a photon result')
        from citkid.pipeline.photon_finder import PHOTONS_GROUP
        ref_grp = root[PHOTONS_GROUP][str(photons)]
    f_reduced = psds.union_freqs(chosen, settings['fmin_mult'],
                                 settings['fmax_div'])
    attrs = dict(name = name, timestreams = list(TIMESTREAMS),
                 settings = settings,
                 reference = None if ref_grp is None else ref_grp.path)
    if choice == 'load':
        # The saved spectra stay until each timestream's are replaced
        out_grp = existing
        out_grp.attrs.update(dl.to_jsonable(attrs))
        if 'f_reduced' in out_grp:
            del out_grp['f_reduced']
        print(f'Computing {out_grp.path} again with its saved review')
    elif choice == 'overwrite':
        out_grp = dl.create_group(root, existing.path, 'analysis',
                                  attrs = attrs, overwrite = True)
        save_notes(out_grp, args.notes)
        saved = {}
        print(f'Overwriting {out_grp.path}')
    else:
        out_grp, _ = dl.new_indexed_group(root, psds.PREFIX, 'analysis',
                                          attrs = attrs)
        save_notes(out_grp, args.notes)
    dl.write_array(out_grp, 'f_reduced', f_reduced)
    print(f'Saving to {out_grp.path}; reduced frequencies '
          f'{f_reduced.tolist()} Hz')
    out = {}
    try:
        # Every timestream's raw spectra first, one window over all of
        # them, then each one's common modes and saving
        keep = keep_in_memory(chosen, settings['memory_gb'],
                              settings.get('cn_chunks') or 1)
        items = [prepare_one(root, ts, j, datasets, out_grp, f_reduced,
                             settings, ref_grp, saved, choice,
                             interactive, existing = existing,
                             keep_x = keep[j])
                 for j, ts in enumerate(chosen)]
        bad = limits = None
        if interactive and choice != 'load':
            limits0 = next((it['limits0'] for it in items
                            if it['limits0']), {})
            bad, limits = review(items, f_reduced, root, limits0)
        for it in items:
            out[it['name']] = finish_one(root, it, settings, out_grp,
                                         f_reduced, choice, bad, limits)
    finally:
        if not out and choice != 'load':
            # Nothing was saved: no empty set is left behind
            del root[out_grp.path]
            print(f'{out_grp.path} removed: nothing was saved')
    print(f'Done: {out_grp.path}')
    return out

def keep_in_memory(chosen, memory_gb, chunks = 1):
    """
    Decide which timestreams stay in memory from the raw pass to the
    common-mode pass: in order, each while the timestreams kept so far,
    its own, and the working copies of the common-mode removal (about
    four times its size, or of one chunk's) fit in ``memory_gb``. The
    others are computed again after the review.

    Parameters:
    chosen (list of dict): the timestreams.
    memory_gb (float): the memory budget, GB.
    chunks (int): ``CN_CHUNKS``. Default 1.

    Returns:
    keep (list of bool): per timestream.
    """
    budget = float(memory_gb) * 1e9
    kept, keep = 0., []
    for ts in chosen:
        size = 8. * len(ts['res_idxs']) * (ts['stop'] - ts['start'])
        ok = kept + size * (1 + 4. / max(1, int(chunks))) <= budget
        keep.append(ok)
        if ok:
            kept += size
        else:
            print(f"{ts['run']} ({ts['name']}): computed again after the "
                  f'review rather than kept in memory ({size / 1e9:.1f} GB '
                  f'with {kept / 1e9:.1f} GB kept; MEMORY_GB {memory_gb})')
    return keep

def prepare_one(
    root, ts, j, datasets, out_grp, f_reduced, settings, ref_grp, saved,
    choice, interactive, existing = None, keep_x = True
):
    """
    Get one timestream ready: the tones it leaves out, its saved review,
    and, for the window, its raw spectra (the saved ones when nothing
    changed, ``psds.same_spectra``, else computed with the calibrated
    timestreams kept in memory for the common-mode pass).

    Parameters:
    root (zarr.Group): the store root.
    ts (dict): the timestream.
    j (int): its position in the set (``timestream{j}``).
    datasets (dict): ``psds.list_timestreams`` output.
    out_grp (zarr.Group): the set's group.
    f_reduced (np.array): the set's reduced frequencies.
    settings (dict): the analysis settings.
    ref_grp (zarr.Group or None): the photon result for deglitching.
    saved (dict): ``psds.saved_review`` of the set being made again.
    choice (str): 'new', 'load' or 'overwrite'.
    interactive (bool): If True, the overview window opens: the raw
        spectra are computed (or kept).
    existing (zarr.Group or None): the set made earlier for the same
        choice, whose spectra may be kept. Default None.
    keep_x (bool): If True (default), the calibrated timestreams stay in
        memory for the common-mode pass; else that pass computes them
        again (``keep_in_memory``).

    Returns:
    item (dict): ``ts``, ``j``, ``name``, ``stage``, ``DS``, ``filters``,
        ``ph_settings``, ``exclude`` (res_idx: reason, from the store's
        marks and ``BAD_TONES``), ``bad0``, ``limits0`` (the saved
        review), ``prev`` (the saved group, or None), ``raw`` (the raw
        spectra, or {} without the window).
    """
    DS = datasets[ts['cal']][ts['dataset']]['DS']
    filters, ph_settings = None, None
    if ref_grp is not None:
        filters, ph_settings = psds.load_photon_reference(ref_grp)
    name = f'timestream{j}'
    stage = f'{out_grp.path}/{name}'
    exclude = {int(r): dl.bad_reason(e) for r, e in dl.bad_tones(
        root, stage,
        tuning = str(ts['source']['group']).split('/')[0]).items()}
    exclude.update({int(r): 'BAD_TONES' for r in BAD_TONES})
    left_out = sorted(set(exclude) & set(ts['res_idxs'].tolist()))
    if left_out:
        print(f"{ts['run']} ({ts['name']}): {len(left_out)} tones left out "
              f'(marked bad): res {left_out}')
    bad0, limits0 = saved.get(name, ({}, {}))
    prev = existing[name] if existing is not None and choice != 'overwrite' \
        and name in existing else None
    raw = {}
    if interactive and choice != 'load':
        # The raw spectra for the overview window (the saved ones when
        # nothing changed); the tones marked bad there stay out of the
        # common-mode fit
        marked = {**exclude, **{int(r): v for r, v in bad0.items()}}
        if prev is not None and psds.same_spectra(prev, ts, settings,
                                                 marked):
            raw = psds.load_timestream(prev)
            raw['sxx_reduced_cn'] = None
            print(f'{prev.path}: raw spectra kept for the review')
        else:
            raw = psds.analyze_timestream(
                root, ts, DS, f_reduced, dict(settings, cn_remove = False),
                filters = filters, photon_settings = ph_settings,
                progress = print, exclude = exclude, keep_x = keep_x)
    return dict(ts = ts, j = j, name = name, stage = stage, DS = DS,
                filters = filters, ph_settings = ph_settings,
                exclude = exclude, bad0 = bad0, limits0 = limits0,
                prev = prev, raw = raw)

def finish_one(root, item, settings, out_grp, f_reduced, choice, bad, limits):
    """
    Compute and save one timestream's spectra after the review: the
    common modes without the tones marked bad, from the timestreams kept
    in memory by ``prepare_one``. Spectra saved earlier for the same
    timestream, settings and marks are kept (or copied into a new set)
    instead of being computed again; ``--overwrite`` always computes.

    Parameters:
    root (zarr.Group): the store root.
    item (dict): ``prepare_one`` output.
    settings (dict): the analysis settings.
    out_grp (zarr.Group): the set's group.
    f_reduced (np.array): the set's reduced frequencies.
    choice (str): 'new', 'load' or 'overwrite'.
    bad (dict or None): the window's marks (res_idx: reason), for every
        timestream. None: no window (the saved review with 'load',
        nothing otherwise).
    limits (dict or None): the window's review limits. None: no window.

    Returns:
    result (dict): ``analyze_timestream`` output (loaded, when kept).
    """
    ts, name, prev, raw = item['ts'], item['name'], item['prev'], item['raw']
    listed = {int(r) for r in ts['res_idxs']}
    if bad is not None:
        ts_bad = {int(r): v for r, v in bad.items() if int(r) in listed}
        ts_limits = dict(limits or {})
    elif choice == 'load':
        ts_bad, ts_limits = dict(item['bad0']), dict(item['limits0'])
    else:
        ts_bad, ts_limits = {}, {}
    exclude = {**item['exclude'], **ts_bad}
    if prev is not None and psds.same_spectra(prev, ts, settings, exclude):
        # Nothing that changes the spectra changed: keep the saved ones
        if prev.path != f'{out_grp.path}/{name}':
            from citkid.zarr_util import copy_group
            copy_group(prev, dl.create_group(out_grp, name, 'analysis',
                                             overwrite = True))
        grp = out_grp[name]
        grp.attrs['limits'] = dl.to_jsonable(dict(ts_limits))
        result = psds.load_timestream(grp)
        result['writes'] = result.get('common_modes', [])
        print(f'{grp.path}: unchanged, spectra kept (--overwrite computes '
              'them again)')
        report(ts, result, settings, ts_bad)
        return result
    result = psds.analyze_timestream(
        root, ts, item['DS'], f_reduced, settings, filters = item['filters'],
        photon_settings = item['ph_settings'], progress = print,
        exclude = exclude, reuse = raw if raw.get('x') else None)
    psds.save_timestream(
        dl.create_group(out_grp, name, 'analysis', overwrite = True),
        ts, result, settings, bad = ts_bad, limits = ts_limits)
    report(ts, result, settings, ts_bad)
    return result

if __name__ == '__main__':
    main(parse_args())
