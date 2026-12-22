"""
02: find and fit the resonances of a VNA sweep (vna{k}, the latest by
default) and save the resonator list for tuning (resonators{k}). Steps
already done are skipped; --redo repeats one. No CRS needed.

Usage:
    python 2_find_resonances.py --device deviceA
    python 2_find_resonances.py --device deviceA --finder auto
    python 2_find_resonances.py --device deviceA --redo fit
"""
import argparse
import os
import numpy as np
from citkid import daq_layout as dl
from citkid.vna.full_sweep import (
    measured_depths, resonator_list, run_full_sweep_fit
)
from citkid.qt_compat import set_theme

################################################################################
################################### Settings ###################################
################################################################################
from settings import DATA_DIR, COOLDOWN, DEVICE, SUFFIX, LIGHT_MODE

FINDER = 'cnn'
FMIN = None
FMAX = None
SPAN_LW = 5.

STEPS = ('find', 'manual', 'fit', 'resonators')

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
    p = argparse.ArgumentParser(description = 'Find and fit resonances.')
    p.add_argument('--data-dir', default = DATA_DIR)
    p.add_argument('--cooldown', default = COOLDOWN)
    p.add_argument('--device', default = DEVICE)
    p.add_argument('--suffix', default = SUFFIX,
                   help = 'store name suffix: <device>_<suffix>.zarr '
                   '(blank: <device>.zarr)')
    p.add_argument('--store', default = None,
                   help = 'store path (instead of data dir/cooldown/device)')
    p.add_argument('--sweep', type = int, default = None,
                   help = 'VNA sweep index (default: the latest)')
    p.add_argument('--finder', default = FINDER, choices = ['cnn', 'auto'])
    p.add_argument('--fmin', type = float, default = FMIN,
                   help = 'look for resonances from this frequency, Hz')
    p.add_argument('--fmax', type = float, default = FMAX,
                   help = 'look for resonances up to this frequency, Hz')
    p.add_argument('--redo', default = None, choices = STEPS,
                   help = 'repeat this step and the ones after it')
    p.add_argument('--no-manual', action = 'store_true',
                   help = "skip the manual check and use the finder's "
                   'list as it is (for simulations and quick looks)')
    p.add_argument('--span-lw', type = float, default = SPAN_LW)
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

def todo(step, done, args):
    """
    Decide whether to run a step.

    Parameters:
    step (str): one of ``STEPS``.
    done (bool): whether its output exists.
    args (argparse.Namespace): options (``redo``).

    Returns:
    run (bool): True if the step must run.
    """
    redo = args.redo is not None and \
        STEPS.index(step) >= STEPS.index(args.redo)
    if done and not redo:
        print(f'{step}: done already (--redo {step} repeats it)')
    return redo or not done

def find(f, z, grp, args):
    """
    Find candidate resonances (``fres_auto``), within --fmin and
    --fmax if given.

    Parameters:
    f, z (np.array): the sweep.
    grp (zarr.Group): the ``vna{k}`` group.
    args (argparse.Namespace): options.
    """
    keep = np.ones(len(f), dtype = bool)
    if args.fmin is not None:
        keep &= f >= float(args.fmin)
    if args.fmax is not None:
        keep &= f <= float(args.fmax)
    if not keep.all():
        f, z = f[keep], z[keep]
        print(f'find: {int(keep.sum())} of {len(keep)} points, '
              f'{f[0] / 1e6:.3f} to {f[-1] / 1e6:.3f} MHz')
    # The range looked in (None: no limit), for 8_export_s21_h5.py's crop
    grp.attrs['find_range'] = [
        None if args.fmin is None else float(args.fmin),
        None if args.fmax is None else float(args.fmax)]
    if args.finder == 'cnn':
        from citkid.vna.res_finder_cnn import run_res_finder_cnn
        run_res_finder_cnn(f, z, grp, overwrite = True)
    else:
        from citkid.vna.res_finder_auto import run_res_finder_auto
        run_res_finder_auto(f, z, grp)
        # No flags from the automatic finder (nor stale ones of the CNN)
        if 'fres_flagged' in grp:
            del grp['fres_flagged']
    if 'res_finder_auto' in grp:
        grp['res_finder_auto'].attrs['kind'] = 'decision'

def manual(f, z, grp, args):
    """
    Check and edit the list (``fres_manual``).

    Parameters:
    f, z (np.array): the sweep.
    grp (zarr.Group): the ``vna{k}`` group.
    args (argparse.Namespace): options (``no_manual``).

    Returns:
    ok (bool): False if the user cancelled.
    """
    if args.no_manual:
        if 'fres_manual' in grp:
            del grp['fres_manual']
        dl.write_array(grp, 'fres_manual', grp['fres_auto'][:])
        grp.attrs['fres_manual_checked'] = False
        print(f"manual: skipped; fres_manual = fres_auto "
              f"({grp['fres_manual'].shape[0]} resonances)")
        return True
    from citkid.vna.res_finder_manual import run_res_finder_manual
    # The CNN's uncertain resonances, for F / D in the window
    flagged = None
    if 'fres_flagged' in grp:
        fres_auto = grp['fres_auto'][:]
        flagged = np.isin(fres_auto, grp['fres_flagged'][:])
        print(f'manual: {int(flagged.sum())} of {len(fres_auto)} '
              'resonances flagged for a look (F / D in the window)')
    fres = run_res_finder_manual(f, z, grp, grp, flagged = flagged)
    if fres is None:
        print('manual: cancelled')
        return False
    grp.attrs['fres_manual_checked'] = True
    return True

def fit(f, z, grp, args):
    """
    Fit every listed resonance (``full_sweep_fit``).

    Parameters:
    f, z (np.array): the sweep.
    grp (zarr.Group): the ``vna{k}`` group.
    args (argparse.Namespace): options.
    """
    res, _ = run_full_sweep_fit(f, z, grp, downward = bool(
        grp.attrs.get('downward', True)), overwrite = True)
    out = grp['full_sweep_fit']
    out.attrs['kind'] = 'analysis'
    # The fit's own 'notes' are its data-quality notes
    if args.notes and args.notes.strip():
        out.attrs['user_notes'] = args.notes.strip()
    n = len(res)
    counts = {name: int(np.sum(out[name][:])) for name in
              ('valid_fr', 'valid_Qi', 'valid_Qc', 'valid_phi')}
    print(f'fit: {n} resonances; reliable: ' + ', '.join(
        f'{k[6:]} {v}' for k, v in counts.items()) +
        ' (Qr and amp as Qc)')

def resonator_depths(root, k, fit_grp, fres, Qr):
    """
    Measure the resonator list's dip depths on the gain-removed sweep
    (``full_sweep.measured_depths``). They rank close pairs for
    ``PAIRS = 'keep_stronger'`` in 3a_tune.py.

    Parameters:
    root (zarr.Group): the store root.
    k (int): the sweep index.
    fit_grp (zarr.Group): its ``full_sweep_fit`` group.
    fres (np.array): the list's frequencies in Hz (``resonator_list``).
    Qr (np.array): its Qr (NaN where unreliable: the median linewidth is
        used there).

    Returns:
    depth (np.array): depths, in the order of ``fres``.
    """
    f, z = dl.load_vna_sweep(root, k)
    gf, gz = fit_grp['gain/f'][:], fit_grp['gain/gain'][:]
    gain = np.interp(f, gf, gz.real) + 1j * np.interp(f, gf, gz.imag)
    return measured_depths(f, z / gain, fres, fres / Qr)

def resonators(root, grp, k, args):
    """
    Save the resonator list for tuning (``resonators{k}``).

    Parameters:
    root (zarr.Group): the store root.
    grp (zarr.Group): the ``vna{k}`` group.
    k (int): the sweep index.
    args (argparse.Namespace): options.

    Returns:
    ok (bool): False if the list is used by a tuning and can't change.
    """
    fit = grp['full_sweep_fit']
    fres, qres, Qr = resonator_list(fit, span_lw = args.span_lw)
    Qr_depth = Qr
    if not np.isfinite(Qr).any():
        # No fit (no phase): the typical linewidth of the dips, else the
        # list's fill value
        lw = fit.attrs.get('settings', {}).get('gain', {}).get('lw')
        Qr_depth = fres / lw if lw and np.isfinite(lw) and lw > 0 \
            else qres * args.span_lw
    depth = resonator_depths(root, k, fit, fres, Qr_depth)
    name = f'resonators{k}'
    users = dl.tunings_using(root, name)
    if users:
        print(f'resonators: {name} is used by {users} and is kept; '
              'take a new VNA sweep for a new list')
        return False
    dl.save_resonators(root, k, fres, qres, f'vna{k}/full_sweep_fit',
                       Qr = Qr, depth = depth, overwrite = True)
    root[name].attrs['span_lw'] = float(args.span_lw)
    save_notes(root[name], args.notes)
    print(f'resonators: saved {len(fres)} as {name} '
          f'({int(np.isfinite(Qr).sum())} with a reliable Qr)')
    return True

def main(args):
    """
    Run the steps that aren't done yet.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    k (int or None): the sweep index, or None if stopped early.
    """
    set_theme(LIGHT_MODE)
    path = store_path(args)
    root = dl.open_store(path, mode = 'a')
    dl.check_store(root)
    k = dl.latest_index(root, 'vna') if args.sweep is None else args.sweep
    grp = root[f'vna{k}']
    f, z = dl.load_vna_sweep(root, k)
    print(f'{path}: vna{k}, {len(f):,} points')
    if todo('find', 'fres_auto' in grp, args):
        find(f, z, grp, args)
    if todo('manual', 'fres_manual' in grp, args):
        if not manual(f, z, grp, args):
            return None
    if todo('fit', 'full_sweep_fit' in grp, args):
        fit(f, z, grp, args)
    if todo('resonators', f'resonators{k}' in root, args):
        if not resonators(root, grp, k, args):
            return None
    return k

if __name__ == '__main__':
    main(parse_args())
