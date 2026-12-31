"""
05b: calibrate timestreams with the pole-inversion calibration
(citkid.xcal.poleinv), into ts_cal{c}: the alternative to
5a_calibrate_streams.py. Later steps (6a-6e, 7) work with either.

One model of each fine sweep (background x one factor per resonance, with
listed neighbors, times a smoothed lineshape correction) is inverted in
closed form for every timestream sample: no IQ circle or x(theta)
polynomial, and the whole circle is valid (HEE peaks included). The fit
uses the whole fine sweep, or only a window of FIT_SPAN_LW linewidths
around the tone (--fit-span-lw; automatic fit only). Rows that need a
look are flagged, never rejected; the review window shows the flagged
rows only (REVIEW = 'flagged', --review flagged) or every row with the
flagged ones first ('all'). There you can draw the fit range (Shift +
drag), fit a fixed number of resonances (e.g. mark a row as double), or
mark a tone bad (Bad Data) if it cannot be recovered.

With BAD_BIFURCATED (or --bad-bifurcated), every row whose only flag is
bifurcated (the fit succeeded and no other check failed) is marked bad
after the automatic fit, as Bad Data would, with reason 'bifurcated' in
the store's tone marks; the review window then skips it (rows already
marked bad are not reviewed again; --review all shows them last).

Outputs per sample (apply_stream_calibration): xt (the full inversion,
for PSDs and pulse heights), xt_hybrid (lower readout noise on a nonlinear
resonator, but biased when its dissipation moves), xit (dissipation, Im x,
same units as x), At and thetat (about the model circle).

With CALIBRATE empty, lists the runs. No CRS needed.

If the readout was compressing, set COMPRESSED (or --compressed): the
calibration is marked, and the report warns that it may be unreliable.

Usage:
    python 5b_calibrate_streams_pole.py --device deviceA
    python 5b_calibrate_streams_pole.py --device deviceA --no-gui
    python 5b_calibrate_streams_pole.py --device deviceA --review all
    python 5b_calibrate_streams_pole.py --device deviceA --fit-span-lw 3
    python 5b_calibrate_streams_pole.py --device deviceA --compressed
    python 5b_calibrate_streams_pole.py --device deviceA --bad-bifurcated
"""
import argparse
import os
from collections import Counter
import numpy as np
from citkid import daq_layout as dl
from citkid.pipeline.analysis import AnalysisRunner
from citkid.pipeline.stream_sources import (
    calibration_group, open_stream_dataset, plan_stream_datasets
)
from citkid.xcal import poleinv
from citkid.zarr_util import to_jsonable
from citkid.qt_compat import set_theme

################################################################################
################################### Settings ###################################
################################################################################
from settings import DATA_DIR, COOLDOWN, DEVICE, SUFFIX, LIGHT_MODE

CALIBRATE = [
    dict(name = 'dark_dec6', chunks = 2),
    dict(name = 'dark_dec0', chunks = (0, 2), tone_sets = [0]),
    dict(run = 3)
]
CALIBRATION_NAME = None
F_AVG = 1
FIT_SPAN_LW = 0.
PARAMS = {}
INTERACTIVE = True
REVIEW = 'flagged'
USE_TONES = True
COMPRESSED = False
BAD_BIFURCATED = False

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
        description = 'Calibrate timestreams (pole inversion).')
    p.add_argument('--data-dir', default = DATA_DIR)
    p.add_argument('--cooldown', default = COOLDOWN)
    p.add_argument('--device', default = DEVICE)
    p.add_argument('--suffix', default = SUFFIX,
                   help = 'store name suffix: <device>_<suffix>.zarr '
                   '(blank: <device>.zarr)')
    p.add_argument('--store', default = None,
                   help = 'store path (instead of data dir/cooldown/device)')
    p.add_argument('--cal', default = CALIBRATION_NAME,
                   help = 'calibration to continue, by name or index, or '
                   'the name of a new one (default: the latest made '
                   'with CALIBRATE by this script, else a new one)')
    p.add_argument('--new', action = 'store_true',
                   help = 'start a new ts_cal group')
    p.add_argument('--no-gui', action = 'store_true',
                   help = 'calibrate in batch only')
    p.add_argument('--review', default = REVIEW, choices = ('flagged', 'all'),
                   help = 'review window: only the flagged rows, or all '
                   'rows (flagged first)')
    p.add_argument('--fit-span-lw', type = float, default = FIT_SPAN_LW,
                   help = 'fit window: fit only within this many linewidths '
                   'of the tone (0: the whole fine sweep), for the '
                   'automatic fit; the review window uses a drawn range')
    p.add_argument('--compressed', action = 'store_true',
                   default = COMPRESSED,
                   help = 'the readout was compressing: mark the '
                   'calibration, so the report warns (see COMPRESSED)')
    p.add_argument('--bad-bifurcated', action = 'store_true',
                   default = BAD_BIFURCATED,
                   help = 'mark rows flagged only bifurcated bad after the '
                   'automatic fit, and leave them out of the review')
    p.add_argument('--notes', default = NOTES,
                   help = 'notes saved with the data (quote multi-line text)')
    return p.parse_args(argv)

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

def tone_overrides(DS):
    """
    The analysis parameters that give the fit every row's tones
    (``get_pole_tones``).

    Parameters:
    DS (DataSet): the tone set's DataSet.

    Returns:
    params (dict): ``pole_tones_given`` (sweep tones, ``fres``) and
        ``pole_tones_ts_given`` (timestream tones, ``ft``), as lists.
    """
    if not USE_TONES:
        return dict(pole_tones_given = [], pole_tones_ts_given = [])
    fres = np.asarray(DS.fres[:], dtype = float)
    ft = np.asarray(DS.ft[:], dtype = float)
    return dict(pole_tones_given = fres.tolist(),
                pole_tones_ts_given = ft.tolist())

def summarize(DS):
    """
    Print how many rows are ok, flagged and rejected, and which flags
    were raised.

    Parameters:
    DS (DataSet): the calibrated DataSet.

    Returns:
    counts (Counter): 'ok', 'flagged', 'rejected', 'missing', and
        'flag:<name>' per flag.
    """
    counts = Counter()
    have = DS.saved_row_mask('pole_status')
    for row in range(len(have)):
        if not have[row]:
            counts['missing'] += 1
            continue
        counts[poleinv.STATUS[int(DS.pole_status[row])]] += 1
        for name in poleinv.flag_names(int(DS.pole_flags[row])):
            counts['flag:' + name] += 1
    rows = ', '.join(f'{counts[k]} {k}' for k in
                     ('ok', 'flagged', 'rejected', 'missing') if counts[k])
    flags = ', '.join(f'{k[5:]} {v}' for k, v in sorted(counts.items())
                      if k.startswith('flag:'))
    print(f'  rows: {rows}' + (f'; flags: {flags}' if flags else ''))
    return counts

def main(args):
    """
    Calibrate the chosen streams, or list the runs.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    datasets (dict or None): name: DataSet, or None if only listed.
    """
    set_theme(LIGHT_MODE)
    path = store_path(args)
    root = dl.open_store(path, mode = 'a')
    dl.check_store(root)
    print(dl.describe_stream_runs(root))
    if not CALIBRATE:
        print('Set CALIBRATE at the top of the script to choose streams.')
        return None
    groups = plan_stream_datasets(root, CALIBRATE)
    cal = calibration_group(root, CALIBRATE, args.new, args.notes,
                            which = args.cal, method = 'pole')
    if args.compressed:
        cal.attrs['compressed'] = True
        print('COMPRESSED: the calibration is marked as made with a '
              'compressing readout; the report will warn')
    datasets = {}
    for name, g in groups.items():
        res = g['resonators']
        fres_all, qres_all = f'{res}/fres_all', f'{res}/qres_all'
        grp = cal.require_group(name)
        # cal_yaml: open_calibration reopens the DataSet with it
        params = dict(pole_fit_span_lw = float(args.fit_span_lw or 0.))
        params.update(PARAMS)
        grp.attrs.update(entries = to_jsonable(g['entries']),
                         resonators = res, f_avg = F_AVG,
                         params = to_jsonable(params),
                         cal_yaml = 'ts_cal_pole', method = 'pole')
        DS = open_stream_dataset(grp, g['sources'], fres_all, qres_all,
                                 f_avg = F_AVG, cal_yaml_path = 'ts_cal_pole')
        datasets[name] = DS
        overrides = dict(params)
        overrides.update(tone_overrides(DS))
        AR = AnalysisRunner(DS, analysis_yaml_path = 'ts_pole',
                            param_overrides = overrides)
        nrows = len(DS.res_idxs[:])
        print(f'{name}: {nrows} rows from {len(g["sources"])} sources')
        if args.bad_bifurcated:
            from citkid.pipeline.interactive.pole import mark_bifurcated_bad
            AR.execute_remaining(verbose = True)
            marked = mark_bifurcated_bad(AR)
            print(f'{name}: {len(marked)} rows flagged only bifurcated '
                  'marked bad (reason: bifurcated)')
        if INTERACTIVE and not args.no_gui:
            from citkid.pipeline.interactive import run_pole_review
            run_pole_review(AR, title = f'Calibrate {cal.path}/{name} '
                            '(pole inversion)', review = args.review)
        AR.execute_remaining(verbose = True)
        summarize(DS)
        has_cal_tones = any(
            (root[s['group']]['res_idxs'][:] < 0).any() for s in g['sources'])
        if has_cal_tones:
            # Calibration tones sit off resonance: the usual off-resonance
            # calibration (no resonator to invert)
            DSc = open_stream_dataset(
                cal.require_group(f'{name}_caltones'), g['sources'],
                fres_all, qres_all, rows = 'calibration', f_avg = F_AVG)
            datasets[f'{name}_caltones'] = DSc
            AnalysisRunner(DSc, analysis_yaml_path = 'ts_offres',
                           param_overrides = PARAMS) \
                .execute_remaining(verbose = True)
    print(f'Done: {cal.path}')
    return datasets

if __name__ == '__main__':
    main(parse_args())
