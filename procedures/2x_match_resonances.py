"""
02x (optional): match the resonances of a VNA sweep of this store (vna{k},
the latest by default) to those of another sweep, by default in another
store (another cooldown or device), in the resonance matcher window.
Both sweeps need their resonator lists (2_find_resonances.py). The match
is saved in this store as res_match{m}; running again on the same pair
offers to load it or start over. No CRS needed.

Usage:
    python 2x_match_resonances.py --device deviceA --other-cooldown cd0
    python 2x_match_resonances.py --device deviceA --other-store a.zarr
    python 2x_match_resonances.py --device deviceA --sweep 1 --other-sweep 0
"""
import argparse
import os
import numpy as np
from citkid import daq_layout as dl
from citkid.vna.res_matcher import run_res_matcher
from citkid.qt_compat import set_theme

################################################################################
################################### Settings ###################################
################################################################################
from settings import DATA_DIR, COOLDOWN, DEVICE, SUFFIX, LIGHT_MODE

SWEEP = None
OTHER_COOLDOWN = None
OTHER_DEVICE = None
OTHER_SUFFIX = None
OTHER_SWEEP = None
INIT_MATCH = 'sorted'
APPLY_FILTER = False
DS2_F_OFFSET = None

NOTES = """
"""

################################################################################
################################### Script #####################################
################################################################################
PREFIX = 'res_match'
OUTPUT_ARRAYS = ('fres1', 'res_idx1', 'group_ids1', 'fres2', 'res_idx2',
                 'group_ids2', 'ambiguous_groups')

def parse_args(argv = None):
    """
    Parse the command-line options (defaults from the settings above).

    Parameters:
    argv (list of str or None): arguments. None (default): sys.argv.

    Returns:
    args (argparse.Namespace): the options.
    """
    p = argparse.ArgumentParser(
        description = 'Match resonances between two VNA sweeps.')
    p.add_argument('--data-dir', default = DATA_DIR)
    p.add_argument('--cooldown', default = COOLDOWN)
    p.add_argument('--device', default = DEVICE)
    p.add_argument('--suffix', default = SUFFIX,
                   help = 'store name suffix: <device>_<suffix>.zarr '
                   '(blank: <device>.zarr)')
    p.add_argument('--store', default = None,
                   help = 'store path (instead of data dir/cooldown/device)')
    p.add_argument('--sweep', type = int, default = SWEEP,
                   help = 'VNA sweep index in this store (default: the '
                   'latest)')
    p.add_argument('--other-cooldown', default = OTHER_COOLDOWN,
                   help = 'cooldown of the other store (default: this one)')
    p.add_argument('--other-device', default = OTHER_DEVICE,
                   help = 'device of the other store (default: this one)')
    p.add_argument('--other-suffix', default = OTHER_SUFFIX,
                   help = 'suffix of the other store (default: this one)')
    p.add_argument('--other-store', default = None,
                   help = 'other store path, directory or zip (instead of '
                   'data dir/other cooldown/other device)')
    p.add_argument('--other-sweep', type = int, default = OTHER_SWEEP,
                   help = 'VNA sweep index in the other store (default: its '
                   'latest, other than --sweep in the same store)')
    p.add_argument('--init-match', default = INIT_MATCH,
                   choices = ['sorted', 'nearest'])
    p.add_argument('--filter', dest = 'apply_filter', default = APPLY_FILTER,
                   action = argparse.BooleanOptionalAction,
                   help = 'start with the highpass filter on')
    p.add_argument('--ds2-offset', type = float, default = DS2_F_OFFSET,
                   help = 'display shift of the other sweep, Hz')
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

def other_store_path(args):
    """
    Return the other store's path.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    path (str): ``--other-store``, or the store of the other cooldown,
        device and suffix (each defaulting to this store's).
    """
    if args.other_store:
        return os.path.expanduser(args.other_store)
    if args.store and args.other_cooldown is None and \
            args.other_device is None and args.other_suffix is None:
        return store_path(args)
    return dl.store_path(
        args.data_dir, args.other_cooldown or args.cooldown,
        args.other_device or args.device,
        args.suffix if args.other_suffix is None else args.other_suffix)

def same_path(a, b):
    """
    Say whether two paths name the same file or folder.

    Parameters:
    a, b (str): the paths.

    Returns:
    same (bool): True if they do.
    """
    return os.path.normcase(os.path.abspath(a)) == \
        os.path.normcase(os.path.abspath(b))

def pick_sweep(root, k, label, exclude = None):
    """
    Choose a sweep and check that it has its resonator list.

    Parameters:
    root (zarr.Group): the store root.
    k (int or None): the sweep index; None: the latest (other than
        ``exclude``).
    label (str): 'this store' or 'the other store', for messages.
    exclude (int or None): a sweep not to choose by default. Default None.

    Returns:
    k (int or None): the sweep index, or None if there is none to use.
    """
    if k is None:
        idxs = [i for i in dl.list_indices(root, 'vna') if i != exclude]
        if not idxs:
            print(f'No VNA sweep to match in {label}')
            return None
        k = idxs[-1]
    if f'vna{k}' not in root:
        print(f'{label}: no vna{k}')
        return None
    if f'resonators{k}' not in root:
        print(f'{label}: vna{k} has no resonator list; run '
              f'2_find_resonances.py --sweep {k} on it first')
        return None
    return k

def load_sweep(root, k):
    """
    Load a sweep and its resonator list.

    Parameters:
    root (zarr.Group): the store root.
    k (int): the sweep index.

    Returns:
    f, z (np.array): the sweep.
    fres (np.array): the resonance frequencies, Hz.
    res_idxs (np.array): their res_idxs.
    """
    f, z = dl.load_vna_sweep(root, k)
    res = dl.load_resonators(root, k)
    return f, z, res['fres_all'], res['res_idxs_all'].astype(np.int64)

def find_match(root, attrs):
    """
    Find an earlier match of the same two sweeps.

    Parameters:
    root (zarr.Group): this store's root.
    attrs (dict): the new match's ``sweep``, ``other_store`` and
        ``other_sweep``.

    Returns:
    grp (zarr.Group or None): the earlier match, or None.
    """
    for i in dl.list_indices(root, PREFIX):
        g = root[f'{PREFIX}{i}']
        a = g.attrs
        if a.get('sweep') != attrs['sweep'] or \
                a.get('other_sweep') != attrs['other_sweep']:
            continue
        if (a.get('other_store') or '') == attrs['other_store'] == '' or (
                a.get('other_store') and attrs['other_store'] and
                same_path(a['other_store'], attrs['other_store'])):
            return g
    return None

def summary(grp):
    """
    Print how the resonances were matched.

    Parameters:
    grp (zarr.Group): the match group.

    Returns:
    counts (dict): ``groups``, ``one_to_one``, ``only1``, ``only2``,
        ``ambiguous``.
    """
    g1, g2 = grp['group_ids1'][:], grp['group_ids2'][:]
    ids = np.union1d(g1, g2)
    n1 = np.array([np.sum(g1 == g) for g in ids])
    n2 = np.array([np.sum(g2 == g) for g in ids])
    counts = dict(groups = len(ids),
                  one_to_one = int(np.sum((n1 == 1) & (n2 == 1))),
                  only1 = int(np.sum(n2 == 0)), only2 = int(np.sum(n1 == 0)),
                  ambiguous = len(grp['ambiguous_groups'][:]))
    print(f"{grp.path}: {counts['groups']} groups, {counts['one_to_one']} "
          f"one-to-one, {counts['only1']} only in this sweep, "
          f"{counts['only2']} only in the other, {counts['ambiguous']} "
          'ambiguous')
    return counts

def main(args):
    """
    Open the matcher on the two sweeps and save the match.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    path (str or None): the match group's path, or None if stopped.
    """
    set_theme(LIGHT_MODE)
    path, other_path = store_path(args), other_store_path(args)
    root = dl.open_store(path, mode = 'a')
    same = same_path(path, other_path)
    other = root if same else dl.open_store(other_path)
    k = pick_sweep(root, args.sweep, 'this store')
    if k is None:
        return None
    m = pick_sweep(other, args.other_sweep, 'the other store',
                   exclude = k if same else None)
    if m is None:
        return None
    if same and m == k:
        print(f'Both sweeps are vna{k} of this store; choose another')
        return None
    f1, z1, fres1, idx1 = load_sweep(root, k)
    f2, z2, fres2, idx2 = load_sweep(other, m)
    attrs = dict(
        sweep = f'vna{k}', resonators = f'resonators{k}',
        other_store = '' if same else os.path.abspath(other_path),
        other_device = str(other.attrs.get('device', '')),
        other_cooldown = str(other.attrs.get('cooldown', '')),
        other_sweep = m, init_match = args.init_match)
    grp = find_match(root, attrs)
    new = grp is None
    if new:
        grp, _ = dl.new_indexed_group(root, PREFIX, 'decision', attrs)
    else:
        grp.attrs.update(attrs)
    if args.notes and args.notes.strip():
        grp.attrs['notes'] = args.notes.strip()
    where = 'this store' if same else other_path
    print(f'{path}: vna{k} ({len(fres1)} resonances) with vna{m} of '
          f'{where} ({len(fres2)} resonances) -> {grp.path}')
    try:
        run_res_matcher(f1, z1, fres1, idx1, f2, z2, fres2, idx2, grp,
                        init_match = args.init_match,
                        apply_filter = args.apply_filter,
                        ds2_f_offset = args.ds2_offset)
    except RuntimeError as exc:
        print(f'Stopped: {exc}')
        return None
    finally:
        if new and not all(name in grp for name in OUTPUT_ARRAYS):
            del root[grp.path]
    if grp.path not in root:
        return None
    # When the match was last saved (a changed match rebuilds the report)
    grp.attrs['matched'] = dl._now()
    summary(grp)
    return grp.path

if __name__ == '__main__':
    main(parse_args())
