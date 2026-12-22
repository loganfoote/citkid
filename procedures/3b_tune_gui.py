"""
03b: make a tuning as 3a_tune.py does, from choices made in a window
opened first: where to start from (a resonator list, or a tuning of
this or another store), what to do about the powers (sweep a list,
sweep around the starting powers, keep them with an offset), whether
to apply PREDICT, and what to do about the frequencies and spans (fq
sweep and finder, the automatic update only, keep the starting ones);
each step's other settings in a parameters window. The window starts
from 3a_tune.py's settings, and its steps run; saves tune{k}.

Usage:
    python 3b_tune_gui.py --device deviceA --modules 1
    python 3b_tune_gui.py --device deviceA --modules 1 --tuning warm
"""
import importlib.util
import os

################################################################################
################################### Settings ###################################
################################################################################
SETUP_WINDOW = True

################################################################################
################################### Script #####################################
################################################################################
def load_base():
    """
    Import 3a_tune.py from this script's folder: its settings are the
    window's starting values, and its steps run.

    Returns:
    base (module): the 3a_tune.py module.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '3a_tune.py')
    spec = importlib.util.spec_from_file_location('tune_base', path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    return base

base = load_base()
SUFFIX = base.SUFFIX

def parse_args(argv = None):
    """
    Parse the command-line options: those of 3a_tune.py, plus
    ``--no-gui``.

    Parameters:
    argv (list of str or None): arguments. None (default): sys.argv.

    Returns:
    args (argparse.Namespace): the options.
    """
    p = base.make_parser('Tune a device, choosing the setup in a window '
                         'first.')
    p.add_argument('--no-gui', action = 'store_true',
                   help = 'no setup window: run as 3a_tune.py')
    return p.parse_args(argv)

def store_path(args):
    """
    Return the device store's path (as 3a_tune.py).

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    path (str): ``--store``, or
        ``<data dir>/<cooldown>/<device>[_<suffix>].zarr``.
    """
    return base.store_path(args)

def setup_window(root, choices):
    """
    Open the setup window on the choices.

    Parameters:
    root (zarr.Group): the store root.
    choices (dict): the starting choices (``3a_tune.choices_from``).

    Returns:
    choices (dict or None): the chosen ones; None if cancelled.
    """
    from citkid.crs.tune_setup_gui import run_tune_setup
    return run_tune_setup(root, choices)

def main(args):
    """
    Choose the setup of a new tuning in the window, then run 3a_tune.py's
    steps that aren't done yet.

    Parameters:
    args (argparse.Namespace): options from ``parse_args``.

    Returns:
    k (int or None): the tuning index (None with ``--list-windows`` or
        a cancelled window).
    """
    window = SETUP_WINDOW and not args.no_gui
    return base.main(args, choose = setup_window if window else None)

if __name__ == '__main__':
    main(parse_args())
