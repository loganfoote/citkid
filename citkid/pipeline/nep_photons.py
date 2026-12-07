"""
NEP from single-photon pulse-height histograms: per tone of a saved
photon result (``photon_finder``, ``photons/<name>``), the width of the
single-photon peak in the height histogram gives the energy resolution,
and with the pulse decay time the NEP (``signal.photons.photon_nep``),
referenced to the power absorbed at the photons' wavelength and scaled
to a target wavelength by the pair-breaking efficiencies. The histogram
estimate is an upper estimate (drift, pile-up and position dependence
widen the peak); the optimal filter's noise gives the readout floor.

Bookkeeping only: the fits are ``signal.photons.fit_height_peak`` and
``photon_nep``. Results are saved as ``nep_photons/<name>``.
"""
import dataclasses
import numpy as np
from .. import daq_layout as dl
from ..signal import photons as ph
from ..signal.photons import PPM
from . import photon_finder as pf

GROUP = 'nep_photons'
EV = 1.602176634e-19

@dataclasses.dataclass
class NepSettings:
    """
    Settings of the NEP estimate.

    Attributes:
    wavelength_nm (float): wavelength of the photons measured, nm.
    eta_pb (float): pair-breaking efficiency at that wavelength.
    target_wavelength_um (float): wavelength the NEP is estimated for,
        um.
    target_eta_pb (float): pair-breaking efficiency at it.
    nbins (int): histogram bins over the height window. Default 120.
    fit_nsigma (float): the Gaussian is fitted within this many sigma
        of the peak. Default 2.5.
    n_iter (int): fit rounds. Default 2.
    min_pulses (int): fewest single-photon pulses a tone needs for an
        estimate (a fit on fewer is far too wide). Default 100.
    """
    wavelength_nm: float = 1550.
    eta_pb: float = 0.1
    target_wavelength_um: float = 25.
    target_eta_pb: float = 0.3

    nbins: int = 120
    fit_nsigma: float = 2.5
    n_iter: int = 2
    min_pulses: int = 100

    @property
    def scale(self):
        """
        Return the factor from the measured to the target wavelength.

        Returns:
        scale (float): ``eta_pb / target_eta_pb``.
        """
        return float(self.eta_pb) / float(self.target_eta_pb)


@dataclasses.dataclass
class HistFits:
    """
    The histogram fit values: global, with overrides per resonator, and
    the review marks (as ``photon_finder.Thresholds``).

    Attributes:
    nbins (int): histogram bins.
    fit_nsigma (float): fit width in sigma.
    overrides (dict): res_idx: dict with any of 'nbins', 'fit_nsigma'.
    bad (dict): res_idx: reason, the fits marked bad in the window.
    limits (dict): review limits of the overview: key: [low, high].
    reviewed (set of int): resonators reviewed in the window.
    """
    nbins: int = 120
    fit_nsigma: float = 2.5
    overrides: dict = dataclasses.field(default_factory = dict)
    bad: dict = dataclasses.field(default_factory = dict)
    limits: dict = dataclasses.field(default_factory = dict)
    reviewed: set = dataclasses.field(default_factory = set)

    def for_tone(self, res_idx):
        """
        Return one resonator's fit values.

        Parameters:
        res_idx (int): resonator index.

        Returns:
        values (dict): 'nbins', 'fit_nsigma'.
        """
        out = dict(nbins = int(self.nbins),
                   fit_nsigma = float(self.fit_nsigma))
        out.update(self.overrides.get(int(res_idx), {}))
        return out

    def set_fit(self, res_idx, nbins, fit_nsigma):
        """
        Give one resonator its own fit values.

        Parameters:
        res_idx (int): resonator index.
        nbins (int): bins.
        fit_nsigma (float): fit width, sigma.
        """
        self.overrides[int(res_idx)] = dict(nbins = int(nbins),
                                            fit_nsigma = float(fit_nsigma))

    def set_fit_all(self, nbins, fit_nsigma):
        """
        Set every resonator's fit values, dropping their own.

        Parameters:
        nbins (int): bins.
        fit_nsigma (float): fit width, sigma.
        """
        self.nbins, self.fit_nsigma = int(nbins), float(fit_nsigma)
        self.overrides.clear()

    def has_own(self, res_idx):
        """
        Say whether a resonator has its own fit values.

        Parameters:
        res_idx (int): resonator index.

        Returns:
        own (bool): True if so.
        """
        return int(res_idx) in self.overrides

    def is_bad(self, res_idx):
        """
        Say whether a resonator's fit is marked bad.

        Parameters:
        res_idx (int): resonator index.

        Returns:
        bad (bool): True if so.
        """
        return int(res_idx) in self.bad

    def set_bad(self, res_idx, reason = ''):
        """
        Mark a resonator's fit bad.

        Parameters:
        res_idx (int): resonator index.
        reason (str): why. Default ''.
        """
        self.bad[int(res_idx)] = str(reason)

    def clear_bad(self, res_idx):
        """
        Clear a resonator's bad mark.

        Parameters:
        res_idx (int): resonator index.
        """
        self.bad.pop(int(res_idx), None)

    def mark_reviewed(self, res_idx):
        """
        Record that the user looked at a resonator.

        Parameters:
        res_idx (int): resonator index.
        """
        self.reviewed.add(int(res_idx))

    def to_dict(self):
        """
        Return the fit values as JSON-ready values.

        Returns:
        values (dict): 'nbins', 'fit_nsigma', 'overrides', 'bad',
            'limits', 'reviewed' (keys as strings, reviewed sorted).
        """
        return dict(nbins = int(self.nbins),
                    fit_nsigma = float(self.fit_nsigma),
                    overrides = {str(k): dict(v)
                                 for k, v in self.overrides.items()},
                    bad = {str(k): str(v) for k, v in self.bad.items()},
                    limits = dict(self.limits),
                    reviewed = sorted(int(r) for r in self.reviewed))

    @classmethod
    def from_dict(cls, values):
        """
        Rebuild the fit values from ``to_dict`` output.

        Parameters:
        values (dict): the saved values.

        Returns:
        fits (HistFits): the fit values.
        """
        return cls(
            nbins = int(values.get('nbins', 120)),
            fit_nsigma = float(values.get('fit_nsigma', 2.5)),
            overrides = {int(k): dict(v)
                         for k, v in values.get('overrides', {}).items()},
            bad = {int(k): str(v) for k, v in values.get('bad', {}).items()},
            limits = dict(values.get('limits', {})),
            reviewed = {int(r) for r in values.get('reviewed', [])})


################################################################################
################################## Analysis ####################################
################################################################################
def tone_heights(grp):
    """
    Read each tone's single-photon candidate heights from a photon
    result: the candidates in its height window seen by this tone alone
    (multiplicity at most 1).

    Parameters:
    grp (zarr.Group): the photon result (``photons/<name>``).

    Returns:
    heights (dict): row: heights, kHz/GHz (np.array).
    """
    pulses = grp['pulses']
    row = pulses['row'][:]
    h = np.asarray(pulses['h'][:], dtype = float)
    keep = np.asarray(pulses['in_window'][:], dtype = bool) & \
        (np.asarray(pulses['mult'][:]) <= 1)
    out = {}
    for r in np.unique(row[keep]):
        out[int(r)] = h[keep & (row == r)]
    return out

def tone_context(grp):
    """
    Read what the estimate needs per tone from a photon result.

    Parameters:
    grp (zarr.Group): the photon result.

    Returns:
    ctx (dict): row: dict with ``res_idx``, ``hmin``, ``hmax``,
        ``sigma_y`` (kHz/GHz), ``tau`` (s), ``h_ph``, ``rate``
        (``rate_ph``, or ``rate``), ``lit``, ``bad`` (in the photon
        result, with its reason), ``status`` (the detection's), ``avg``
        (mean photon pulse, x), ``p`` (its maximum) and ``dt``.
    """
    rows = grp['rows'][:]
    n = len(rows)
    get = lambda key, default: np.asarray(grp[key][:]) if key in grp \
        else np.full(n, default)
    res_idxs = grp['res_idxs'][:]
    status = grp['status'][:]
    hmin, hmax = grp['hmin'][:], grp['hmax'][:]
    sigma_y, tau = grp['sigma_y'][:], grp['tau'][:]
    h_ph = get('h_ph', np.nan)
    rate = get('rate_ph', np.nan) if 'rate_ph' in grp else get('rate', np.nan)
    lit = get('lit', True)
    bad = get('bad', False)
    reason = get('bad_reason', '')
    avg = grp['avg_pulse'][:] if 'avg_pulse' in grp else None
    p = grp['p'][:] if 'p' in grp else None
    dt = float(grp.attrs['dt'])
    out = {}
    for i, r in enumerate(rows):
        out[int(r)] = dict(
            res_idx = int(res_idxs[i]), hmin = float(hmin[i]),
            hmax = float(hmax[i]), sigma_y = float(sigma_y[i]),
            tau = float(tau[i]), h_ph = float(h_ph[i]), rate = float(rate[i]),
            lit = bool(lit[i]), bad = bool(bad[i]), bad_reason = str(reason[i]),
            status = str(status[i]),
            avg = None if avg is None else np.asarray(avg[i], dtype = float),
            p = None if p is None else (int(p[i]) if np.isfinite(p[i])
                                        else -1),
            dt = dt)
    return out

def analyze_tone(h, ctx, settings, fit):
    """
    Estimate one tone's NEP from its height histogram.

    Parameters:
    h (np.array): the tone's single-photon candidate heights, kHz/GHz.
    ctx (dict): ``tone_context`` entry.
    settings (NepSettings): the wavelengths and efficiencies.
    fit (dict): ``HistFits.for_tone`` output.

    Returns:
    res (dict): ``n_events``, ``mu_h``, ``sigma_h`` (kHz/GHz),
        ``sigma_frac`` (sigma_h / mu_h), ``noise_frac`` (sigma_y /
        mu_h), ``sigma_e_mev`` (energy resolution), ``nep_hist`` and
        ``nep_noise`` (W/rtHz at the measured wavelength, from the
        histogram width and from the filter noise), ``nep_hist_target``
        and ``nep_noise_target`` (at the target wavelength), ``tau``,
        ``pileup_frac``, ``hist`` ((centres, counts, popt) for the
        plots) and ``res_idx``; or the error message (str) if the fit
        fails or the tone has no lifetime.
    """
    if not np.isfinite(ctx['tau']) or ctx['tau'] <= 0:
        return 'no decay time'
    if len(h) < int(settings.min_pulses):
        return f'{len(h)} pulses, fewer than {int(settings.min_pulses)}'
    try:
        mu, sigma, hist = ph.fit_height_peak(
            h, ctx['hmin'], ctx['hmax'], nbins = int(fit['nbins']),
            nsig = float(fit['fit_nsigma']), n_iter = settings.n_iter)
    except (RuntimeError, ValueError) as err:
        return f'histogram fit failed: {err}'
    if not np.isfinite(mu) or mu <= 0 or not np.isfinite(sigma):
        return 'histogram fit failed'
    wl = float(settings.wavelength_nm) * 1e-9
    e_ph = ph.photon_energy(wl)
    sigma_frac = float(sigma / mu)
    noise_frac = float(ctx['sigma_y'] / mu)
    nep_hist = ph.photon_nep(sigma_frac, ctx['tau'], wl)
    nep_noise = ph.photon_nep(noise_frac, ctx['tau'], wl)
    n_tmpl = 0 if ctx['avg'] is None else len(ctx['avg'])
    return dict(
        res_idx = ctx['res_idx'], n_events = int(len(h)), mu_h = float(mu),
        sigma_h = float(sigma), sigma_frac = sigma_frac,
        noise_frac = noise_frac, sigma_e_mev = 1e3 * sigma_frac * e_ph / EV,
        nep_hist = nep_hist, nep_noise = nep_noise,
        nep_hist_target = nep_hist * settings.scale,
        nep_noise_target = nep_noise * settings.scale, tau = ctx['tau'],
        pileup_frac = float(1. - np.exp(-ctx['rate'] * n_tmpl * ctx['dt']))
        if np.isfinite(ctx['rate']) else np.nan,
        hist = hist)

def analyze_result(grp, settings, fits, rows = None, heights = None,
                   ctx = None):
    """
    Estimate the NEP of every tone of a photon result (``analyze_tone``).

    Parameters:
    grp (zarr.Group): the photon result.
    settings (NepSettings): the settings.
    fits (HistFits): the fit values.
    rows (list of int or None): rows to run. Default None: all.
    heights (dict or None): ``tone_heights`` output, read if None.
    ctx (dict or None): ``tone_context`` output, read if None.

    Returns:
    results (dict): row: ``analyze_tone`` result, or the error message
        (str): the detection's status, 'marked bad in the photon
        result: <reason>', 'unlit', 'no pulses', '<n> pulses, fewer
        than <min_pulses>'.
    """
    heights = tone_heights(grp) if heights is None else heights
    ctx = tone_context(grp) if ctx is None else ctx
    out = {}
    for r in (ctx if rows is None else rows):
        c = ctx[int(r)]
        if c['status']:
            out[int(r)] = c['status']
        elif c['bad']:
            out[int(r)] = 'marked bad in the photon result: ' \
                + (c['bad_reason'] or 'no reason given')
        elif not c['lit']:
            out[int(r)] = 'unlit'
        elif int(r) not in heights or not len(heights[int(r)]):
            out[int(r)] = 'no pulses'
        else:
            out[int(r)] = analyze_tone(heights[int(r)], c, settings,
                                       fits.for_tone(c['res_idx']))
    return out

def summary(results, fits, ctx, key = 'nep_hist_target'):
    """
    Summarize the good tones' NEP.

    Parameters:
    results (dict): ``analyze_result`` output.
    fits (HistFits): the fit values (the bad marks).
    ctx (dict): ``tone_context`` output.
    key (str): the result key summarized. Default 'nep_hist_target'.

    Returns:
    values (np.array): the good tones' values.
    n_bad (int): fits marked bad.
    n_failed (int): tones without an estimate.
    """
    good, n_bad, n_failed = [], 0, 0
    for r, res in results.items():
        if not isinstance(res, dict):
            n_failed += 1
        elif fits.is_bad(ctx[int(r)]['res_idx']):
            n_bad += 1
        else:
            good.append(res[key])
    return np.array(good, dtype = float), n_bad, n_failed

################################################################################
################################### Saving #####################################
################################################################################
def results_group(root):
    """
    Return the store's photon-NEP results group, making it if needed.

    Parameters:
    root (zarr.Group): the store root, writable.

    Returns:
    grp (zarr.Group): the group.
    """
    return dl.require_group(root, GROUP, 'analysis')

def list_results(root):
    """
    List the saved photon-NEP results.

    Parameters:
    root (zarr.Group): the store root.

    Returns:
    names (list of str): result names, sorted.
    """
    if GROUP not in root:
        return []
    return sorted(root[GROUP].group_keys())

def save_result(grp, photons, results, fits, settings, ctx):
    """
    Save one photon result's NEP estimate.

    Layout of ``grp``: attrs ``photons`` (the photon result's path),
    ``run``, ``name``, ``tone_set``, ``settings`` (``NepSettings``),
    ``fits`` (``HistFits``), ``scale``, ``e_ph`` (J); per tone (in the
    photon result's row order): ``rows``, ``res_idxs``, ``status`` ('' if
    estimated, else why not), ``n_events``, ``mu_h``, ``sigma_h``,
    ``sigma_frac``, ``noise_frac``, ``sigma_e_mev``, ``nep_hist``,
    ``nep_noise``, ``nep_hist_target``, ``nep_noise_target``, ``tau``,
    ``rate``, ``pileup_frac``, ``nbins``, ``fit_nsigma``, ``bad``,
    ``bad_reason``; and the histograms ``hist_x``, ``hist_counts``
    ((ntones, max bins), NaN-padded) and ``hist_popt`` ((ntones, 3)).

    Parameters:
    grp (zarr.Group): the (new, empty) group.
    photons (zarr.Group): the photon result.
    results (dict): ``analyze_result`` output.
    fits (HistFits): the fit values.
    settings (NepSettings): the settings.
    ctx (dict): ``tone_context`` output.
    """
    rows = [int(r) for r in photons['rows'][:]]
    res_idxs = [ctx[r]['res_idx'] for r in rows]
    ok = [isinstance(results.get(r), dict) for r in rows]
    a = photons.attrs
    grp.attrs.update(dl.to_jsonable(dict(
        photons = photons.path, run = a.get('run'), name = a.get('name'),
        tone_set = a.get('tone_set'), calibration = a.get('calibration'),
        source = a.get('source'), tuning = a.get('tuning'), dt = a.get('dt'),
        settings = dataclasses.asdict(settings), fits = fits.to_dict(),
        scale = settings.scale,
        e_ph = ph.photon_energy(float(settings.wavelength_nm) * 1e-9))))

    def per_tone(key, default = np.nan):
        """
        Collect one value per tone.
        """
        return np.array([results[r][key] if g else default
                         for r, g in zip(rows, ok)], dtype = float)

    dl.write_array(grp, 'rows', np.asarray(rows, dtype = np.int64))
    dl.write_array(grp, 'res_idxs', np.asarray(res_idxs, dtype = np.int64))
    dl.write_array(grp, 'status', np.array(
        ['' if g else str(results.get(r, 'not run'))
         for r, g in zip(rows, ok)]))
    for key in ('mu_h', 'sigma_h', 'sigma_frac', 'noise_frac', 'sigma_e_mev',
                'nep_hist', 'nep_noise', 'nep_hist_target',
                'nep_noise_target', 'tau', 'pileup_frac'):
        dl.write_array(grp, key, per_tone(key))
    dl.write_array(grp, 'n_events', per_tone('n_events', 0).astype(np.int64))
    dl.write_array(grp, 'rate', np.array([ctx[r]['rate'] for r in rows],
                                         dtype = float))
    dl.write_array(grp, 'nbins', np.array(
        [fits.for_tone(ri)['nbins'] for ri in res_idxs], dtype = np.int64))
    dl.write_array(grp, 'fit_nsigma', np.array(
        [fits.for_tone(ri)['fit_nsigma'] for ri in res_idxs], dtype = float))
    dl.write_array(grp, 'bad', np.array([fits.is_bad(ri) for ri in res_idxs],
                                        dtype = bool))
    dl.write_array(grp, 'bad_reason', np.array(
        [fits.bad.get(int(ri), '') for ri in res_idxs]))
    nb = max([len(results[r]['hist'][0]) for r, g in zip(rows, ok) if g]
             + [1])
    hx = np.full((len(rows), nb), np.nan)
    hc = np.full((len(rows), nb), np.nan)
    hp = np.full((len(rows), 3), np.nan)
    for i, (r, g) in enumerate(zip(rows, ok)):
        if g:
            x, counts, popt = results[r]['hist']
            hx[i, :len(x)], hc[i, :len(x)] = x, counts
            hp[i] = popt
    dl.write_array(grp, 'hist_x', hx)
    dl.write_array(grp, 'hist_counts', hc)
    dl.write_array(grp, 'hist_popt', hp)

def describe_result(grp):
    """
    Describe one saved estimate in a few lines.

    Parameters:
    grp (zarr.Group): the result (``nep_photons/<name>``).

    Returns:
    text (str): the description.
    """
    a = grp.attrs
    s = a.get('settings', {})
    fits = HistFits.from_dict(a.get('fits', {}))
    nep = np.asarray(grp['nep_hist_target'][:], dtype = float)
    bad = np.asarray(grp['bad'][:], dtype = bool)
    good = nep[np.isfinite(nep) & ~bad]
    med = f'{np.median(good):.3g}' if len(good) else 'none'
    return (f"from {a.get('photons')}: {s.get('wavelength_nm')} nm photons "
            f"to {s.get('target_wavelength_um')} um\n"
            f"created {a.get('created')}; {len(good)} tones estimated, "
            f"{int(bad.sum())} marked bad; median NEP at the target "
            f'{med} W/rtHz\n{len(fits.overrides)} tones with their own fit')

def describe_results(root):
    """
    Describe the saved estimates, one line each.

    Parameters:
    root (zarr.Group): the store root.

    Returns:
    text (str): the lines, or a line saying there are none.
    """
    names = list_results(root)
    if not names:
        return 'Previous results: none'
    lines = ['Previous results:']
    for name in names:
        a = root[GROUP][name].attrs
        s = a.get('settings', {})
        lines.append(f"  {name}: from {a.get('photons')}, "
                     f"{s.get('wavelength_nm')} nm to "
                     f"{s.get('target_wavelength_um')} um, {a.get('created')}")
    return '\n'.join(lines)

################################################################################
################################### Report #####################################
################################################################################
def same_wavelength(wavelength_nm, target_um, tol = 0.01):
    """
    Say whether the photons measured are at the target wavelength, so
    that the scaled values are the unscaled ones.

    Parameters:
    wavelength_nm (float): the photons' wavelength, nm.
    target_um (float): the target wavelength, um.
    tol (float): relative tolerance. Default 0.01.

    Returns:
    same (bool): True if within the tolerance.
    """
    try:
        a, b = float(wavelength_nm) * 1e-3, float(target_um)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= tol * max(abs(b), 1e-30)

def result_table(root, grp):
    """
    Tabulate a saved estimate per tone.

    Parameters:
    root (zarr.Group): the store root.
    grp (zarr.Group): the result.

    Returns:
    table (pd.DataFrame): ``res_idx``, ``fres`` (Hz), ``status``,
        ``n_events``, ``rate``, ``tau_us``, ``mu_h``, ``sigma_frac``,
        ``noise_frac``, ``sigma_e_mev``, ``nep_hist``, ``nep_noise``,
        ``nep_hist_target``, ``nep_noise_target``, ``bad``,
        ``bad_reason``.
    """
    import pandas as pd
    from .report import tone_frequencies
    get = lambda k: np.asarray(grp[k][:])
    return pd.DataFrame(dict(
        res_idx = get('res_idxs').astype(int),
        fres = tone_frequencies(root, grp), status = get('status').astype(str),
        n_events = get('n_events').astype(int), rate = get('rate'),
        tau_us = get('tau') * 1e6, mu_h = get('mu_h'),
        sigma_frac = get('sigma_frac'), noise_frac = get('noise_frac'),
        sigma_e_mev = get('sigma_e_mev'), nep_hist = get('nep_hist'),
        nep_noise = get('nep_noise'),
        nep_hist_target = get('nep_hist_target'),
        nep_noise_target = get('nep_noise_target'),
        bad = get('bad').astype(bool), bad_reason = get('bad_reason')))

def figure(root, grp, name = ''):
    """
    Draw a saved estimate: the NEP of every good tone against frequency
    at both wavelengths, and their histograms.

    Parameters:
    root (zarr.Group): the store root.
    grp (zarr.Group): the result.
    name (str): the result's name, for the title. Default ''.

    Returns:
    fig (matplotlib.figure.Figure): the figure.
    """
    import matplotlib.pyplot as plt
    t = result_table(root, grp)
    s = grp.attrs.get('settings', {})
    good = t[~t['bad'] & np.isfinite(t['nep_hist_target'])]
    fig, axes = plt.subplots(1, 2, figsize = (12, 4))
    ax = axes[0]
    f = good['fres'].to_numpy(dtype = float) / 1e6
    labels = [(f"{s.get('target_wavelength_um')} um, histogram",
               'nep_hist_target', 's'),
              (f"{s.get('target_wavelength_um')} um, filter noise",
               'nep_noise_target', '.')]
    if not same_wavelength(s.get('wavelength_nm'),
                           s.get('target_wavelength_um')):
        # The photons' own wavelength too, unless it is the target
        labels = [(f"{s.get('wavelength_nm')} nm, histogram", 'nep_hist',
                   'o'),
                  (f"{s.get('wavelength_nm')} nm, filter noise",
                   'nep_noise', '.')] + labels
    for label, key, marker in labels:
        ax.semilogy(f, good[key], marker, ms = 4, label = label)
    ax.set_xlabel('Frequency (MHz)')
    ax.set_ylabel('NEP (W/rtHz)')
    ax.grid(alpha = 0.3)
    ax.legend(fontsize = 7)
    ax = axes[1]
    if len(good):
        lo = np.nanmin(good[['nep_noise_target', 'nep_noise']].to_numpy())
        hi = np.nanmax(good[['nep_hist_target', 'nep_hist']].to_numpy())
        bins = np.logspace(np.log10(lo) - 0.2, np.log10(hi) + 0.2, 41)
        for label, key, _ in labels:
            ax.hist(good[key], bins, histtype = 'step', label = label)
        ax.set_xscale('log')
        med = np.median(good['nep_hist_target'])
        ax.axvline(med, color = 'k', ls = '--', lw = 0.8)
        ax.set_title(f'{len(good)} tones; median at the target {med:.3g} '
                     'W/rtHz', fontsize = 9)
    ax.set_xlabel('NEP (W/rtHz)')
    ax.set_ylabel('tones')
    ax.legend(fontsize = 7)
    fig.suptitle(f'NEP from photons: {name}', fontsize = 10)
    fig.tight_layout()
    return fig
