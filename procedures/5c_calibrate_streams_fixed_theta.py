"""
05c: calibrate timestreams as 5a (gain, IQ circle, x(theta) polynomial),
but fit the polynomial over a fixed theta band of the fine sweep: from
``xcal_theta_min_offset`` above the sweep's lowest theta to
``xcal_theta_max_offset`` below its highest, wherever the timestream lies.
Use it when the timestream spans a wide theta range (large pulses to
calibrate rather than cut), so the fit stays clear of the sweep's ends,
where df/dtheta diverges. First in a window (drag the band edges on the x
vs theta plot), then in batch, into ts_cal{c}. With CALIBRATE empty, lists
the runs. No CRS needed. 5a and 5b_calibrate_streams_pole.py are the
alternatives; later steps work with any of them.

Usage:
    python 5c_calibrate_streams_fixed_theta.py --device deviceA
    python 5c_calibrate_streams_fixed_theta.py --device deviceA --no-gui
"""
import argparse
import os
from citkid import daq_layout as dl
from citkid.pipeline.analysis import AnalysisRunner
from citkid.pipeline.interactive import run_iq_ts_analysis, run_ts_analysis
from citkid.pipeline.stream_sources import (
    calibration_group, open_stream_dataset, plan_stream_datasets
)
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
PARAMS = {}
INTERACTIVE = True
FIT_IQ = False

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
        description = 'Calibrate timestreams over a fixed theta band.')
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
                   'with CALIBRATE by 5c, else a new one)')
    p.add_argument('--new', action = 'store_true',
                   help = 'start a new ts_cal group')
    p.add_argument('--fit-iq', action = 'store_true', default = FIT_IQ,
                   help = 'also fit each resonance (nonlinear IQ fit) in '
                   'the window and in batch, for the report')
    p.add_argument('--no-gui', action = 'store_true',
                   help = 'calibrate in batch only')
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

def fit_resonances(AR, grp):
    """
    Fit the resonances (``fit_iq``, the nonlinear IQ fit) of the rows
    the window did not fit, and record that the DataSet has the fits.

    Parameters:
    AR (AnalysisRunner): the DataSet's runner (after the calibration).
    grp (zarr.Group): the DataSet's group (attribute ``iq_fit``).

    Returns:
    rows (np.array): the rows fit here.
    """
    import numpy as np
    step = next(s for s in AR.analysis_steps if s.name == 'fit_iq')
    rows = np.flatnonzero(~AR.DS.saved_row_mask('iq_popt'))
    if len(rows):
        AR.execute_step(step, data_idx = rows, user_params = {'iq_mask': None})
    grp.attrs['iq_fit'] = True
    return rows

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
                            which = args.cal, method = 'theta_fixed')
    datasets = {}
    for name, g in groups.items():
        res = g['resonators']
        fres_all, qres_all = f'{res}/fres_all', f'{res}/qres_all'
        grp = cal.require_group(name)
        grp.attrs.update(entries = to_jsonable(g['entries']),
                         resonators = res, f_avg = F_AVG,
                         params = to_jsonable(dict(PARAMS)))
        DS = open_stream_dataset(grp, g['sources'], fres_all, qres_all,
                                 f_avg = F_AVG)
        datasets[name] = DS
        AR = AnalysisRunner(DS, analysis_yaml_path = 'ts_fixed_theta',
                            param_overrides = PARAMS)
        nrows = len(DS.res_idxs[:])
        print(f'{name}: {nrows} rows from {len(g["sources"])} sources')
        if INTERACTIVE and not args.no_gui:
            title = f'Calibrate {cal.path}/{name} (fixed theta band)'
            if args.fit_iq:
                run_iq_ts_analysis(AR, title = title)
            else:
                run_ts_analysis(AR, title = title)
        AR.execute_remaining(verbose = True)
        if args.fit_iq:
            fit_resonances(AR, grp)
        has_cal_tones = any(
            (root[s['group']]['res_idxs'][:] < 0).any() for s in g['sources'])
        if has_cal_tones:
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
