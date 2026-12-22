"""
Convert a full VNA sweep taken without the CRS (another VNA, another lab,
an old file), given as (f, z), to a zarr device store
(``citkid.daq_layout``): the next ``vna{k}``, in the layout of
``1_vna_sweep.py``, so ``2_find_resonances.py``, the VNA report and
``8_export_s21_h5.py`` run on it the same way. A sweep without usable phase
is saved too; its resonances are found by hand (``--finder auto``) and
saved with NaN parameters, since it can't be fit.

Typical use (e.g. in a notebook, with a loader written for the data):

    f, z = clean(f, z)
    info = describe(f, z)
    plot_sweep(f, z)
    k = sweep_to_zarr(path, device, cooldown, f, z, info,
                      setup = SETUP, measurement = MEASUREMENT, notes = '')

Nothing was recorded by a CRS, so ``SETUP`` (the readout chain,
``daq_layout.SETUP_KEYS``) and ``MEASUREMENT`` (``MEASUREMENT_KEYS``: how
the sweep was taken) are the only record of it.
"""
import numpy as np
from .. import daq_layout as dl

# How a converted sweep was taken (None or '' if unknown), saved as the
# sweep's 'measurement' attribute. sweep_direction: 'up', 'down', or ''
# (unknown: downward is assumed, which matters for nonlinear fits only).
MEASUREMENT_KEYS = ('instrument', 'measured', 'measured_by', 'power_dbm',
                    'power_at_device_dbm', 'if_bandwidth_hz', 'averages',
                    'sweep_direction', 'source_files')

def measurement_template():
    """
    Return an empty measurement description to fill in.

    Returns:
    measurement (dict): ``MEASUREMENT_KEYS``, all empty.
    """
    return {k: ([] if k == 'source_files' else None if k in (
        'power_dbm', 'power_at_device_dbm', 'if_bandwidth_hz', 'averages')
        else '') for k in MEASUREMENT_KEYS}

def clean(f, z):
    """
    Make a sweep float64 / complex128, drop non-finite points, and sort
    it by frequency.

    Parameters:
    f (array-like): frequencies in Hz (a complex array's real part is
        used).
    z (array-like): S21, complex (or real: |S21| without phase).

    Returns:
    f (np.array): frequencies in Hz, ascending.
    z (np.array): complex S21.

    Raises:
    ValueError: if f and z have different lengths.
    """
    f = np.real(np.asarray(f)).astype(np.float64).ravel()
    z = np.asarray(z).astype(np.complex128).ravel()
    if f.shape != z.shape:
        raise ValueError(f'f and z have different lengths ({len(f)}, '
                         f'{len(z)})')
    ok = np.isfinite(f) & np.isfinite(z)
    if not ok.all():
        print(f'Dropped {int((~ok).sum())} non-finite points')
    f, z = f[ok], z[ok]
    o = np.argsort(f, kind = 'stable')
    return f[o], z[o]

def describe(f, z, verbose = True):
    """
    Measure a sweep's step and spacing, check its phase and units, and
    print a summary.

    Parameters:
    f (np.array): frequencies in Hz, ascending (``clean``).
    z (np.array): complex S21.
    verbose (bool): If True (default), print the summary and warnings.

    Returns:
    info (dict): ``step`` (median df/f), ``spacing`` ('geometric' or
        'linear'), ``phase_problem`` (None, 'missing' or 'fake',
        ``sweep_info.phase_problem``), ``warnings`` (list of str).
    """
    from .sweep_info import phase_problem
    up = np.diff(f) > 0
    df = np.diff(f)[up]
    rel = df / f[1:][up]
    # Geometric spacing: df/f constant; linear: df constant
    spacing = 'geometric' if np.std(np.log(rel)) < np.std(np.log(df)) \
        else 'linear'
    step = float(np.median(rel))
    problem, _ = phase_problem(z)
    mag_db = 20 * np.log10(np.maximum(np.abs(z), 1e-300))
    warn = []
    if f[-1] < 1e5:
        warn.append(f'frequencies end at {f[-1]:g}: in MHz or GHz, not Hz?')
    if np.median(np.abs(z)) > 100:
        warn.append('|S21| is large: dB passed as linear?')
    n_rep = len(f) - len(np.unique(f))
    if n_rep:
        warn.append(f'{n_rep} repeated frequencies (averaged when fitting)')
    if problem:
        warn.append(f'no usable phase ({problem}): find the resonances '
                    'with --finder auto; they are saved unfit (NaN)')
    if verbose:
        print(f'{len(f):,} points, {f[0] / 1e6:.3f} to {f[-1] / 1e6:.3f} MHz')
        print(f'step: median df = {np.median(df):.4g} Hz, df/f = {step:.3g} '
              f'({spacing} spacing)')
        print(f'|S21|: {np.median(mag_db):.1f} dB median, {mag_db.min():.1f} '
              f'to {mag_db.max():.1f} dB')
        print(f"phase: {'usable' if problem is None else problem}")
        for w in warn:
            print(f'WARNING: {w}')
    return dict(step = step, spacing = spacing, phase_problem = problem,
                warnings = warn)

def plot_sweep(f, z, title = ''):
    """
    Plot |S21| (dB) and the unwrapped phase against frequency, to check a
    sweep before converting it.

    Parameters:
    f (np.array): frequencies in Hz.
    z (np.array): complex S21.
    title (str): figure title. Default ''.

    Returns:
    fig (matplotlib.figure.Figure): the figure.
    """
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 1, sharex = True, figsize = (12, 7))
    axs[0].plot(f / 1e6, 20 * np.log10(np.maximum(np.abs(z), 1e-300)),
                lw = 0.6)
    axs[0].set_ylabel('|S21| (dB)')
    axs[1].plot(f / 1e6, np.unwrap(np.angle(z)), lw = 0.6)
    axs[1].set_ylabel('phase (rad, unwrapped)')
    axs[1].set_xlabel('frequency (MHz)')
    for ax in axs:
        ax.grid(True, alpha = 0.3)
    fig.suptitle(title)
    fig.tight_layout()
    return fig

def save_sweep(root, f, z, info = None, measurement = None, notes = ''):
    """
    Save a converted sweep as the next ``vna{k}`` of a store, as
    ``crs.procedures.vna_sweep_to_store`` does, with one band covering the
    whole sweep (no CRS: no NCO, module or Nyquist zone, saved as NaN and
    0) and ``converted`` / ``measurement`` attributes in place of the CRS
    settings.

    Parameters:
    root (zarr.Group): the store root, writable.
    f, z (np.array): the sweep (``clean``).
    info (dict or None): ``describe``. None (default): measured here.
    measurement (dict or None): ``MEASUREMENT_KEYS`` (empty values are
        left out). Default None.
    notes (str): notes; blank is not saved. Default ''.

    Returns:
    k (int): the sweep's index.
    """
    if info is None:
        info = describe(f, z, verbose = False)
    m = {key: v for key, v in dict(measurement or {}).items()
         if v not in (None, '', [])}
    direction = str(m.get('sweep_direction', '')).lower()
    settings = dict(
        amplitude = m.get('power_dbm'), nsamps = m.get('averages'),
        step = info['step'], fmin = float(f[0]), fmax = float(f[-1]),
        spacing = info['spacing'], downward = direction != 'up',
        npoints_per_ch = None, converted = True, measurement = m,
        phase_problem = info['phase_problem'],
        setup = dict(root.attrs.get('setup', {})))
    grp, k = dl.new_indexed_group(root, 'vna', 'raw',
                                  attrs = dl.to_jsonable(settings))
    try:
        dl.save_vna_sweep(
            grp, f, z, chunk_edges = [[f[0], f[-1]]], chunk_ncos = [np.nan],
            chunk_modules = [0], chunk_passes = [0], chunk_zones = [0],
            chunk_nchannels = [1], chunk_times = [np.nan])
        if notes and notes.strip():
            grp.attrs['notes'] = notes.strip()
    except BaseException:
        del root[dl.set_name(k, 'vna')]
        raise
    return k

def sweep_to_zarr(path, device, cooldown, f, z, info = None, setup = None,
                  measurement = None, notes = ''):
    """
    Create (or open) a device store and save a converted sweep in it
    (``save_sweep``).

    Parameters:
    path (str or os.PathLike): the store, e.g. from
        ``daq_layout.store_path``.
    device, cooldown (str): the store's device and cooldown.
    f, z (np.array): the sweep (``clean``).
    info (dict or None): ``describe``. Default None: measured here.
    setup (dict or None): the readout chain (``daq_layout.SETUP_KEYS``),
        saved when the store is created. Default None.
    measurement (dict or None): ``MEASUREMENT_KEYS``. Default None.
    notes (str): notes saved with the sweep. Default ''.

    Returns:
    k (int): the sweep's index.
    """
    root = dl.create_store(path, device, cooldown, setup = setup)
    return save_sweep(root, f, z, info, measurement, notes)
