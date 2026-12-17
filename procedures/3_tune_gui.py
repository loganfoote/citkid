"""
03 (setup): make a tuning from choices made in a window opened first:
where to start from (a resonator list, or a tuning of this or another
store), what to do about the powers (sweep a list, sweep around the
starting powers, keep them with an offset), whether to apply PREDICT,
and what to do about the frequencies and spans (fq sweep and finder,
the automatic update only, keep the starting ones); each step's other
settings in a parameters window. The steps are those of 3_tune.py,
which this script uses; saves tune{k}.

Usage:
    python 3_tune_gui.py --device deviceA --modules 1
    python 3_tune_gui.py --device deviceA --modules 1 --no-gui
    python 3_tune_gui.py --device deviceA --modules 1 --tuning warm
"""
import argparse
import asyncio
import importlib.util
import os
import re
import numpy as np
from citkid import daq_layout as dl
from citkid.crs.procedures import stitched_power_sweep
from citkid.qt_compat import set_theme

################################################################################
################################### Settings ###################################
################################################################################
from settings import (SERIAL_NUMBER, INTERFACE, MODULES, DATA_DIR, COOLDOWN,
                      DEVICE, SUFFIX, SETUP, LIGHT_MODE)

# Tuning setup
SETUP_WINDOW = True
TUNING_NAME = None
START_TUNING = None
START_STORE = None
POWERS_MODE = 'sweep'
POWER_OFFSETS = np.arange(-6., 7., 3.)
KEEP_OFFSET = 0.
FREQUENCIES = 'finder'
PREDICT = None
PREDICT_KWARGS = {}

# Plan
RESONATORS = None
MIN_SEP_LW = 5.
PAIRS = 'drop_both'
EDGE_MARGIN = 10e6
STREAM_DEC = 6
N_CAL_TONES = 0
CAL_MIN_SEP_LW = 10.
WINDOWS = None
FMIN = None
FMAX = None

# Power sweep
POWERS = np.arange(-60., -35., 3)
SHUFFLE = False
SEED = 0
NPOINTS_FINE = 1000
NPOINTS_GAIN = 50
GAIN_SPAN_FACTOR = 10
NSAMPS = 200

# Power fits
F_AVG = 4
A_FIT_RANGE = (0.05, 0.8)
ANL = 0.5
ARES_LIMITS = (-60., -35.)
FALLBACK_NEAREST = 100

# fq_finder
FRES_UPDATE_METHOD = 'spacing_fit'
NPOINTS_UPDATE = None
RMV_GAIN_SIMPLE = True

NOTES = """
"""

################################################################################
################################### Script #####################################
################################################################################
SHARED = ('TUNING_NAME', 'RESONATORS', 'MIN_SEP_LW', 'PAIRS', 'EDGE_MARGIN',
          'STREAM_DEC', 'N_CAL_TONES', 'CAL_MIN_SEP_LW', 'WINDOWS', 'FMIN',
          'FMAX', 'POWERS', 'SHUFFLE', 'SEED', 'NPOINTS_FINE', 'NPOINTS_GAIN',
          'GAIN_SPAN_FACTOR', 'NSAMPS', 'F_AVG', 'A_FIT_RANGE', 'ANL',
          'ARES_LIMITS', 'FALLBACK_NEAREST', 'FRES_UPDATE_METHOD',
          'NPOINTS_UPDATE', 'RMV_GAIN_SIMPLE', 'PREDICT', 'SETUP', 'NOTES')
POWER_MODES = ('sweep', 'around', 'keep')
FREQUENCY_MODES = ('finder', 'auto', 'keep')
# The settings each step's parameters window holds
PARAM_GROUPS = dict(
    plan = ('PAIRS', 'EDGE_MARGIN', 'STREAM_DEC', 'CAL_MIN_SEP_LW', 'WINDOWS',
            'FMIN', 'FMAX'),
    sweeps = ('SHUFFLE', 'SEED', 'NPOINTS_FINE', 'NPOINTS_GAIN',
              'GAIN_SPAN_FACTOR', 'NSAMPS'),
    power_fits = ('F_AVG', 'A_FIT_RANGE', 'ANL', 'ARES_LIMITS',
                  'FALLBACK_NEAREST'),
    fq_finder = ('FRES_UPDATE_METHOD', 'NPOINTS_UPDATE', 'RMV_GAIN_SIMPLE'),
)

def load_base():
    """
    Import 3_tune.py from this script's folder (its steps are reused)
    with this script's settings in it.

    Returns:
    base (module): the 3_tune.py module.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '3_tune.py')
    spec = importlib.util.spec_from_file_location('tune_base', path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    sync_base(base)
    return base

def sync_base(base):
    """
    Push this script's settings into the 3_tune.py module, so its steps
    use them.

    Parameters:
    base (module): the 3_tune.py module.
    """
    g = globals()
    for name in SHARED:
        setattr(base, name, g[name])

base = load_base()

def parse_args(argv = None):
    """
    Parse the command-line options (defaults from the settings above).

    Parameters:
    argv (list of str or None): arguments. None (default): sys.argv.

    Returns:
    args (argparse.Namespace): the options.
    """
    p = argparse.ArgumentParser(
        description = 'Tune a device, choosing the setup first.')
    p.add_argument('--serial', type = int, default = SERIAL_NUMBER)
    p.add_argument('--iface', default = INTERFACE)
    p.add_argument('--data-dir', default = DATA_DIR)
    p.add_argument('--cooldown', default = COOLDOWN)
    p.add_argument('--device', default = DEVICE)
    p.add_argument('--suffix', default = SUFFIX,
                   help = 'store name suffix: <device>_<suffix>.zarr '
                   '(blank: <device>.zarr)')
    p.add_argument('--store', default = None,
                   help = 'store path (instead of data dir/cooldown/device)')
    p.add_argument('--modules', type = int, nargs = '+', default = MODULES)
    p.add_argument('--resonators', type = int, default = RESONATORS,
                   help = 'resonator list index (default: the latest)')
    p.add_argument('--tuning', default = TUNING_NAME,
                   help = 'the tuning, by name or index: continued if it '
                   'exists, else made (default: the latest, or a first '
                   'one)')
    p.add_argument('--start-tuning', default = START_TUNING,
                   help = 'the tuning to start from (name or index; '
                   'default: none, a plan from the resonator list)')
    p.add_argument('--start-store', default = START_STORE,
                   help = 'the store of --start-tuning (default: this one)')
    p.add_argument('--powers', choices = POWER_MODES, default = POWERS_MODE,
                   help = 'sweep the powers, sweep around the start\'s, or '
                   'keep the start\'s')
    p.add_argument('--frequencies', choices = FREQUENCY_MODES,
                   default = FREQUENCIES,
                   help = 'fq sweep and finder, fq sweep with the automatic '
                   "update only, or keep the start's")
    p.add_argument('--no-gui', action = 'store_true',
                   help = 'no setup window: the settings decide; the fq '
                   "finder window still opens for 'finder'")
    p.add_argument('--redo', default = None, choices = base.REDOABLE,
                   help = 'repeat this step and the ones after it')
    p.add_argument('--simulate', action = 'store_true',
                   help = "sweep the store's simulated device")
    p.add_argument('--windows', type = int, nargs = '+', default = WINDOWS,
                   help = 'NCO windows to use (default: all)')
    p.add_argument('--list-windows', action = 'store_true',
                   help = 'print the NCO windows of a new tuning and stop')
    p.add_argument('--fmin', type = float, default = FMIN,
                   help = 'lowest tone frequency, Hz (default: no limit)')
    p.add_argument('--fmax', type = float, default = FMAX,
                   help = 'highest tone frequency, Hz (default: no limit)')
    p.add_argument('--notes', default = NOTES,
                   help = 'notes saved with the data (quote multi-line text)')
    return p.parse_args(argv)

################################################################################
def store_path(args):
    """
    Return the device store's path (as 3_tune.py).

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    path (str): ``--store``, or
        ``<data dir>/<cooldown>/<device>[_<suffix>].zarr``.
    """
    return base.store_path(args)

def script_params(args):
    """
    Collect the step parameters the setup window can change, from the
    settings (and the options that override them).

    Parameters:
    args (argparse.Namespace): options.

    Returns:
    params (dict): group -> {name: value}: the groups of
        ``PARAM_GROUPS``, plus ``predict`` (``PREDICT_KWARGS``) when
        ``PREDICT`` is set.
    """
    g = globals()
    params = {group: {name: g[name] for name in names}
              for group, names in PARAM_GROUPS.items()}
    params['plan'].update(WINDOWS = args.windows, FMIN = args.fmin,
                          FMAX = args.fmax)
    if PREDICT is not None:
        params['predict'] = dict(PREDICT_KWARGS)
    return params

def choices_from(args):
    """
    Collect the setup choices from the settings and options.

    Parameters:
    args (argparse.Namespace): options.

    Returns:
    choices (dict): as ``tune_setup_gui.TuneSetupDialog.read``, plus
        ``predict_available`` (``PREDICT`` is set).
    """
    return dict(start_store = args.start_store,
                start_tuning = args.start_tuning, powers = args.powers,
                powers_list = [float(v) for v in POWERS],
                power_offsets = [float(v) for v in POWER_OFFSETS],
                keep_offset = float(KEEP_OFFSET),
                predict = PREDICT is not None,
                predict_available = PREDICT is not None,
                frequencies = args.frequencies, resonators = args.resonators,
                min_sep_lw = MIN_SEP_LW, n_cal_tones = N_CAL_TONES,
                modules = args.modules, name = args.tuning,
                params = script_params(args))

def check_choices(choices):
    """
    Refuse choices that need a start point without one, or that copy a
    tuning of this store.

    Parameters:
    choices (dict): the choices.

    Raises:
    ValueError: for an impossible choice.
    """
    has_start = choices.get('start_tuning') is not None
    if choices['powers'] not in POWER_MODES:
        raise ValueError(f"POWERS_MODE {choices['powers']!r}: one of "
                         f'{POWER_MODES}')
    if choices['frequencies'] not in FREQUENCY_MODES:
        raise ValueError(f"FREQUENCIES {choices['frequencies']!r}: one of "
                         f'{FREQUENCY_MODES}')
    if not has_start and choices['powers'] != 'sweep':
        raise ValueError(f"POWERS_MODE {choices['powers']!r} needs a start "
                         'point (START_TUNING)')
    if not has_start and choices['frequencies'] == 'keep':
        raise ValueError("FREQUENCIES 'keep' needs a start point "
                         '(START_TUNING)')
    if has_start and choices.get('start_store') is None and \
            choices['powers'] == 'keep' and choices['frequencies'] == 'keep':
        raise ValueError('keeping both the powers and the frequencies of a '
                         'tuning of this store makes a copy: choose a sweep')
    if choices['powers'] == 'around' and not len(choices['power_offsets']):
        raise ValueError("POWERS_MODE 'around' needs POWER_OFFSETS")
    if choices['powers'] == 'sweep' and not len(choices['powers_list']):
        raise ValueError("POWERS_MODE 'sweep' needs POWERS")
    if choices.get('predict') and PREDICT is None:
        raise ValueError('PREDICT is None: nothing to apply')

def apply_choices(choices, args):
    """
    Put the window's plan values into the settings and options the
    steps read.

    Parameters:
    choices (dict): the choices.
    args (argparse.Namespace): options (changed in place).
    """
    g = globals()
    g['MIN_SEP_LW'] = float(choices['min_sep_lw'])
    g['N_CAL_TONES'] = int(choices['n_cal_tones'])
    g['TUNING_NAME'] = choices.get('name')
    if choices['powers'] == 'sweep':
        g['POWERS'] = np.asarray(choices['powers_list'], dtype = float)
    g['KEEP_OFFSET'] = float(choices.get('keep_offset') or 0.)
    params = choices.get('params') or {}
    for group, names in PARAM_GROUPS.items():
        for name, value in (params.get(group) or {}).items():
            if name in names:
                g[name] = value
    g['PREDICT_KWARGS'] = dict(params.get('predict') or {})
    plan = params.get('plan') or {}
    args.windows = plan.get('WINDOWS', args.windows)
    args.fmin = plan.get('FMIN', args.fmin)
    args.fmax = plan.get('FMAX', args.fmax)
    args.resonators = choices.get('resonators')
    if choices.get('modules'):
        args.modules = list(choices['modules'])
    args.tuning = choices.get('name')
    args.start_store = choices.get('start_store')
    args.start_tuning = choices.get('start_tuning')
    args.powers = choices['powers']
    args.frequencies = choices['frequencies']
    sync_base(base)

def setup_attrs(choices):
    """
    Write the choices as the tuning's setup entries, beside the readout
    chain (``SETUP``).

    Parameters:
    choices (dict): the choices.

    Returns:
    setup (dict): ``SETUP`` plus ``start``, ``powers``, ``predict``
        and ``frequencies``.
    """
    start = 'resonator list' if choices.get('start_tuning') is None else \
        (f"{choices['start_tuning']} of {choices['start_store']}"
         if choices.get('start_store') else str(choices['start_tuning']))
    powers = choices['powers']
    if powers == 'around':
        powers += ' ' + ', '.join(f'{v:g}' for v in
                                  choices['power_offsets']) + ' dB'
    elif powers == 'keep' and choices.get('keep_offset'):
        powers += f" {choices['keep_offset']:+g} dB"
    predict = 'no'
    if choices.get('predict'):
        kwargs = choices.get('params', {}).get('predict') or {}
        predict = 'yes' + (' ' + ', '.join(f'{k} = {v!r}' for k, v in
                                           kwargs.items()) if kwargs else '')
    return dl.to_jsonable(dict(SETUP, start = start, powers = powers,
                               predict = predict,
                               frequencies = choices['frequencies']))

def save_parameters(tune, choices):
    """
    Save the step parameters a tuning was made with.

    Parameters:
    tune (zarr.Group): the tuning.
    choices (dict): the choices (``params``).
    """
    params = {group: dict(values) for group, values in
              (choices.get('params') or {}).items()}
    tune.attrs['parameters'] = dl.to_jsonable(params)

def start_source(root, choices):
    """
    Find the tuning to start from.

    Parameters:
    root (zarr.Group): the store root.
    choices (dict): the choices.

    Returns:
    src_root (zarr.Group): the root of the store holding it.
    store (str or None): that store's path; None for this store.
    src (zarr.Group): the tuning.

    Raises:
    KeyError: if there is no such tuning, or it has no tones.
    """
    store = choices.get('start_store')
    if store is None:
        src_root = root
    else:
        store = os.path.expanduser(store)
        src_root = dl.open_store(store)
    src = dl.find_tuning(src_root, choices['start_tuning'])
    if src is None:
        raise KeyError(f"no tuning {choices['start_tuning']!r} to start from"
                       f"{'' if store is None else ' in ' + store}")
    if 'tones' not in src:
        raise KeyError(f'{src.basename} has no tones to start from')
    return src_root, store, src

def make_tuning(root, args, path, choices):
    """
    Make the new tuning: a plan from the resonator list without a start
    point (``3_tune.plan``), else the start's tones as ``tones_init``
    (at the frequencies, spans and powers ``PREDICT`` returns; another
    store's tuning copied in first) with its powers as the choice when
    they are kept.

    Parameters:
    root (zarr.Group): the store root.
    args (argparse.Namespace): options.
    path (str): store path.
    choices (dict): the choices.

    Returns:
    tune (zarr.Group or None): the new tuning (None with
        ``--list-windows``).
    """
    if choices.get('start_tuning') is None:
        tune = base.plan(root, args, path)
        if tune is not None:
            tune.attrs['setup'] = setup_attrs(choices)
            save_parameters(tune, choices)
        return tune
    src_root, store, src = start_source(root, choices)
    # The start by its group name, whatever it was called
    choices = dict(choices, start_tuning = src.basename)
    started = dict(store = store, group = src.basename)
    keep_powers = choices['powers'] == 'keep'
    if store is None:
        tune, k = dl.new_tuning(root, src.attrs['resonators'], attrs = dict(
            ported_from = started, ported_powers = keep_powers),
            name = args.tuning)
        dl.write_tune_config(tune, src['crs_config'].attrs['config'])
    else:
        k = dl.port_tuning(src_root, int(src.basename[4:]), path)
        tune = root[dl.set_name(k, 'tune')]
        del tune['tones']    # the tones step makes the new ones
        tune.attrs['ported_powers'] = keep_powers
        tune.attrs['name'] = tune.basename if args.tuning is None \
            else str(args.tuning)
    tune.attrs['setup'] = setup_attrs(choices)
    save_parameters(tune, choices)
    tune.attrs['power_offsets'] = [float(v) for v in
                                   choices.get('power_offsets') or []]
    keep_offset = float(choices.get('keep_offset') or 0.)
    tune.attrs['keep_offset'] = keep_offset
    base.save_notes(tune, args.notes)
    t = dl.load_tones(src['tones'])
    fres, qres, ares = t['fres'], t['qres'], t['ares']
    predict = bool(choices.get('predict')) and PREDICT is not None
    if predict:
        out = PREDICT(fres.copy(), qres.copy(), ares.copy(), **PREDICT_KWARGS)
        if len(out) != 3:
            raise ValueError('PREDICT must return fres_pred, qres_pred and '
                             'ares_pred')
        fres, qres, ares = (np.asarray(v, dtype = float) for v in out)
        if any(v.shape != t[key].shape for v, key in
               ((fres, 'fres'), (qres, 'qres'), (ares, 'ares'))):
            raise ValueError('PREDICT must return fres_pred, qres_pred and '
                             'ares_pred of the same shapes as fres, qres '
                             'and ares')
        if not all(np.isfinite(v).all() for v in (fres, qres, ares)):
            raise ValueError('PREDICT returned non-finite values')
    init = dl.create_group(tune, 'tones_init', 'decision', attrs = dict(
        source = f'{src.basename}/tones', ported_from = started,
        predicted = predict, stream_dec = STREAM_DEC))
    # The start's powers travel with the tones (the sweep around them
    # and the kept powers read them)
    dl.save_tones(
        init, fres, qres, ares, t['res_idxs'], tone_set = t['tone_set'],
        tone_module = t['tone_module'],
        source = dict(fres = f'{src.basename}/tones/fres',
                      qres = f'{src.basename}/tones/qres',
                      ares = f'{src.basename}/tones/ares'))
    if keep_powers:
        grp = dl.create_group(tune, 'power_choice', 'decision', attrs = dict(
            notes = (args.notes or '').strip(), ported_from = started,
            source = f'{src.basename}/tones/ares', offset = keep_offset))
        n = len(ares)
        for name, value in (('ares', ares + keep_offset),
                            ('res_idxs', t['res_idxs']),
                            ('fallback', np.zeros(n, bool)),
                            ('user_chosen', np.zeros(n, bool))):
            dl.write_array(grp, name, value)
    print(f'plan: tune{k} from {src.basename} of '
          f"{store or 'this store'}: {len(fres)} tones; powers "
          f"{choices['powers']}"
          + (f' {keep_offset:+g} dB' if keep_powers and keep_offset else '')
          + f", frequencies {choices['frequencies']}"
          + (', predicted' if predict else ''))
    return tune

def tuning_choices(tune):
    """
    Read the choices a tuning was made with.

    Parameters:
    tune (zarr.Group): the tuning.

    Returns:
    powers (str): 'sweep', 'around' or 'keep' ('sweep' for a tuning of
        3_tune.py).
    frequencies (str): 'finder', 'auto' or 'keep' ('finder' likewise).
    """
    setup = tune.attrs.get('setup') or {}
    powers = str(setup.get('powers') or 'sweep').split(' ')[0]
    if powers not in POWER_MODES:
        powers = 'keep' if tune.attrs.get('ported_powers') else 'sweep'
    frequencies = str(setup.get('frequencies') or 'finder')
    if frequencies not in FREQUENCY_MODES:
        frequencies = 'finder'
    return powers, frequencies

def done(tune, step):
    """
    Decide whether a step's output exists, a kept step counting as done.

    Parameters:
    tune (zarr.Group): the tuning.
    step (str): one of ``3_tune.STEPS``.

    Returns:
    done (bool): True if the step is done.
    """
    powers, frequencies = tuning_choices(tune)
    if frequencies == 'keep' and step in ('fq_sweep', 'fq_finder'):
        return True
    if powers == 'keep' and step in ('power_sweep', 'power_fits'):
        return 'power_choice' in tune
    return base.done(tune, step)

def power_sweep_around(root, tune, args, path, offsets):
    """
    Take the power sweep around the start's powers: at each offset, every
    tone at its own start power plus the offset.

    Parameters:
    root (zarr.Group): the store root.
    tune (zarr.Group): the tuning.
    args (argparse.Namespace): options.
    path (str): store path.
    offsets (list of float): the offsets, dB.
    """
    t = dl.load_tones(tune['tones_init'])
    ares0 = np.asarray(t['ares'], dtype = float)
    if not np.isfinite(ares0).all():
        raise ValueError("the start's powers are not all known: a sweep "
                         "around them needs every tone's power")
    offsets = np.asarray(offsets, dtype = float)
    aress = ares0[np.newaxis, :] + offsets[:, np.newaxis]
    ncos = tune['crs_config'].attrs['config']['tone_sets']

    async def run():
        """
        Connect, check the board against the tuning, and sweep.
        """
        crs = await base.connect(args, path,
                                 offset = base.STEPS.index('power_sweep'))
        dl.check_crs_identity(root, crs)
        dl.check_tune_config(tune, crs)
        grp = dl.require_group(tune, 'power_sweep', 'raw')
        base.save_notes(grp, args.notes)
        grp.attrs.update(dict(powers = [float(p) for p in offsets],
                              around = True, shuffle = SHUFFLE, seed = SEED))
        await stitched_power_sweep(
            crs, t['fres'], aress, t['qres'], t['res_idxs'], t['tone_set'],
            t['tone_module'], ncos, grp, shuffle = SHUFFLE, seed = SEED,
            **base.sweep_kwargs())
        grp.attrs['complete'] = True

    asyncio.run(run())
    print(f'power_sweep: done, {len(offsets)} offsets around the start\'s '
          'powers')

def tones_kept(tune, args):
    """
    Save the final tone list with the start's frequencies and spans
    (``tones_init``) at the chosen powers, without the tones marked bad
    globally in this tuning.

    Parameters:
    tune (zarr.Group): the tuning.
    args (argparse.Namespace): options.
    """
    t = dl.load_tones(tune['tones_init'])
    name = tune.basename
    root = dl.store_root(tune)
    bad = dl.bad_tones(root, f'{name}/tones')
    keep = np.array([int(r) not in bad for r in t['res_idxs']], dtype = bool)
    if (~keep).any():
        print(f"{int((~keep).sum())} tones marked bad in the store's tone "
              f"marks are left out: res {t['res_idxs'][~keep].tolist()}")
    ares = tune['power_choice/ares'][:]
    grp = dl.create_group(tune, 'tones', 'decision', overwrite = True)
    base.save_notes(grp, args.notes)
    dl.save_tones(
        grp, t['fres'][keep], t['qres'][keep], ares[keep],
        t['res_idxs'][keep], tone_set = t['tone_set'][keep],
        tone_module = t['tone_module'][keep], source = dict(
            fres = f'{name}/tones_init/fres', qres = f'{name}/tones_init/qres',
            ares = f'{name}/power_choice/ares',
            res_idxs = f'{name}/tones_init/res_idxs',
            tone_set = f'{name}/tones_init/tone_set'))
    print(f'tones: {int(keep.sum())} tones saved in {name}/tones with the '
          "start's frequencies and spans")

def main(args):
    """
    Choose the setup, then run the steps that aren't done yet.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    k (int or None): the tuning index (None with ``--list-windows`` or
        a cancelled window).
    """
    set_theme(LIGHT_MODE)
    sync_base(base)
    path = store_path(args)
    root = dl.open_store(path, mode = 'a')
    dl.check_store(root)
    tune = dl.find_tuning(root, args.tuning)
    if tune is None:
        if args.redo:
            raise ValueError('--redo applies to an existing tuning')
        if args.tuning is not None and \
                re.fullmatch(r'(?:tune)?\d+', str(args.tuning).strip()):
            raise KeyError(f'no tuning {args.tuning!r}')
        choices = choices_from(args)
        if SETUP_WINDOW and not args.no_gui:
            from citkid.crs.tune_setup_gui import run_tune_setup
            choices = run_tune_setup(root, choices)
            if choices is None:
                print('Tuning setup cancelled')
                return None
        check_choices(choices)
        apply_choices(choices, args)
        tune = make_tuning(root, args, path, choices)
        if tune is None:
            return None
    else:
        print(f'{path}: continuing {tune.basename} '
              f'({dl.tuning_name(tune)!r})')
    powers, frequencies = tuning_choices(tune)
    redo = base.STEPS.index(args.redo) if args.redo else len(base.STEPS)
    if args.redo == 'power_fits' and 'fq_sweep' in tune:
        raise ValueError('the fq sweep was taken at the chosen powers; '
                         'start a new tuning (a new TUNING_NAME name) to '
                         'choose them again')
    for step in base.STEPS[1:]:
        if done(tune, step) and base.STEPS.index(step) < redo:
            print(f'{step}: done already')
            continue
        if step == 'power_sweep' and powers == 'around':
            offsets = list(tune.attrs.get('power_offsets') or [])
            if not offsets:
                raise ValueError(f'{tune.basename} records no power '
                                 'offsets for its sweep around the start')
            power_sweep_around(root, tune, args, path, offsets)
        elif step in ('power_sweep', 'fq_sweep'):
            base.sweep(root, tune, args, path, step)
        elif step == 'power_fits':
            base.power_fits(tune, args)
        elif step == 'fq_finder':
            base.fq_finder(tune, window = frequencies == 'finder')
            if not done(tune, 'fq_finder'):
                if base.ask_make_tones(tune):
                    base.tones(tune, args)
                    print('fq_finder: not finished; run again to '
                          'continue it, then --redo tones')
                else:
                    print('fq_finder: not finished; run again to '
                          'continue')
                break
        elif frequencies == 'keep':
            tones_kept(tune, args)
        else:
            base.tones(tune, args)
    return int(tune.basename[4:])

if __name__ == '__main__':
    main(parse_args())
