"""
Pole-inversion timestream calibration ("poleinv").

One physical model is fit to the gain-removed fine sweep and inverted in
closed form for every timestream sample, instead of a circle fit plus a
polynomial x(theta) over a masked window.

Model
-----
The gain-removed fine sweep is a background times one factor per resonance:

    z(f) = bg(f) * prod_k R_k(f)
    bg(f) = g0 (1 + g1 (f - f_ref) / MHz) exp(-2 pi i (f - f_ref) tau)
    R_k(f) = 1 - (amp_k / cos phi_k) e^{i phi_k} / (1 + 2 i y_k)

with y_k the nonlinear detuning of resonance k (``res.funcs.get_y``, from
y0 = Qr (f - fr) / fr and the nonlinearity a; citkid's nonlinear_iq
convention, amp = Qr / Qc). Usually there is one resonance (the target).
Listed neighbors (``fres_all``) inside or near the window, and unlisted
resonances found in the sweep, are added as more factors (``calibrate``).

Inversion
---------
At a fixed tone ft every factor but the target's is a constant, so it is
folded into g0, and the target alone is inverted. With
R = 1 - kappa / (f - p), p = fr + i fr / (2 Qr) and
kappa = (amp / cos phi) e^{i phi} fr / (2 i Qr) (kappa depends on Qc and phi
only), a sample R_t inverts exactly:

    p_eff(t) = ft - kappa / (1 - R_t)
    p_bare(t) = p_eff(t) + beta |1 - R_t|^2,   beta = a fr / (Qr |q|^2)
    x_c(t) = (p_bare(t) - p0) / ft

The second line removes the Kerr shift (proportional to the stored energy).
Re x_c is x as now defined (x = 1 - f_eq / ft, referred to the tone);
Im x_c = delta(fr / 2 Qr) / ft is the dissipation quadrature in the same
units. Every sample on the circle inverts: no theta window, no polynomial.

Lineshape correction
--------------------
Real sweeps often differ from the model by a few percent (a slightly
nonlinear readout amplifier, shallow or odd lineshapes). The ratio of the
sweep to the model, q(f) = z(f) / model(f) - 1, is smoothed (cubic smoothing
spline, weighted by the local sweep noise, smoothing chosen by generalized
cross-validation) and kept as a table (``fit_correction``). Each sample is
divided by 1 + q(f*) at its own swept-equivalent frequency
f* = ft (1 - x_bare) before the inversion, iterating on f* (``apply``).
The model still sets how a dissipation change moves a sample off the curve,
Im x, and the curve beyond the sweep (q is held at its end values there);
the correction makes the curve follow the sweep. In simulation it changes
nothing where the model is right; on real sweeps it brought the sweep
self-consistency from ~0.03 to ~0.01 linewidths. Its size near resonance is
the ``lineshape`` flag. The pole model alone is still checked: a model that
misses the sweep near resonance (``pole_misfit``) or overall (``nrmse``) is
flagged, because the correction can follow a sweep the model misses
entirely, and the calibration is then the correction, not the model. (A
model-free spline of the sweep alone was tried and dropped: it cannot tell
a dissipation step from a frequency step beyond first order, so it read
1-2.5 linewidth pulses ~13 % high, and it gets Im x wrong.)

Outputs per sample (``apply``)
------------------------------
- x ("hybrid", default): the linear inversion plus the energy term evaluated
  on the sample projected radially onto the model circle, so amplifier
  (radial) noise does not enter x through the energy term (2-3x lower
  readout noise in Sxx for a ~ 0.3-0.6 in simulation). On a nonlinear
  resonator it is biased whenever the resonator's own dissipation moves:
  pulses read low (0.5-0.7 of the truth for a = 0.3-0.6 in simulation)
  and Sxx reads high when Im x noise is comparable to the x noise. Exact
  on a linear resonator.
- x_bare: the full inversion. Unbiased (pulses and Sxx within 0.2 % in
  simulation, nonlinear included); use it for pulse heights.
- xi: Im x_c (dissipation), for "Im Sxx".
- A, theta: amplitude and phase about the model circle centre, in the
  normalised frame (off-resonance = 1), same convention as At / thetat.

Limits
------
A neighbor with its own readout tone within a few linewidths changes its
nonlinear state, and the drive it sees, during the multitone sweep. The sweep
then does not determine the fixed-tone map, so these rows are flagged
(``driven_neighbor``) instead of trusted. Bifurcated rows (a > 4 sqrt(3) / 9)
are flagged; nothing is rejected automatically (a row that cannot be
recovered is marked bad by hand).

Fit window
----------
By default the whole fine sweep is fitted, most of it off resonance. With
``fit_span_lw`` (``pole_fit_span_lw``) only the sweep within that many
linewidths of the tone is used, for the model, the
lineshape correction and the checks; a neighbor beyond the window is then
neither fitted nor taken in by the correction.
"""
import warnings
import numpy as np
from scipy import optimize, signal
from ..res.funcs import get_y

BIFURCATION_A = 4 * np.sqrt(3) / 9

# Per-row storage (pipeline): resonance table columns, background vector,
# info vector, flag bits, decisions and status codes
NMAX = 5
RES_COLS = ('fr', 'Qr', 'amp', 'phi', 'a', 'tone', 'tone_ts', 'kind')
KINDS = ('target', 'listed', 'unlisted', 'forced')
BG_COLS = ('g0_re', 'g0_im', 'tau', 'g1', 'f_ref', 'ft_sweep')
INFO_COLS = ('n_listed', 'n_extra', 'nrmse', 'sweep_inv_err', 'chi2_single',
             'chi2', 'sigma', 'tone_linewidths', 'a', 'decision',
             'lineshape')
FLAG_NAMES = ('fit_failed', 'nrmse', 'fr_in_sweep', 'span_linewidths',
              'bifurcated', 'a_near_bif', 'phi', 'tone_linewidths',
              'sweep_inv_err', 'extra_resonance', 'double_ambiguous',
              'driven_neighbor', 'lineshape', 'multi_resonance',
              'pole_misfit')
# largest miss of the pole model alone (no correction) within 2 linewidths
# of the resonance, as a fraction of the loop diameter, that is not flagged
POLE_MISFIT_MAX = 0.1
# Lineshape correction table: NQ points of (u, Re q, Im q), u = (f - ft) / lw
NQ = 256
CORR_COLS = ('u', 'q_re', 'q_im')
# largest move of the curve by the lineshape correction (within 2
# linewidths, fraction of the loop diameter) that is not flagged. On one
# 110-row tone set the median was 0.04 and 10 % of rows exceeded 0.08 (the
# visibly distorted or noisy sweeps)
LINESHAPE_MAX = 0.08
# most listed neighbors fitted with the target (the closest to the window)
MAX_LISTED = 4
DECISIONS = {'auto': 0, 'single': 1, 'two': 2, 'three': 3, 'four': 4,
             'reject': -1, 'keep': -2}
STATUS = ('ok', 'flagged', 'rejected')


################################################################################
#################################### Model #####################################
################################################################################
def res_factor(f, fr, Qr, amp, phi, a, downward = True, df = np.nan):
    """
    One resonance's factor.

    Parameters:
    f (np.array): frequencies in Hz.
    fr, Qr, amp, phi, a (float): resonance parameters (citkid convention).
    downward (bool): sweep direction for the nonlinear root.
    df (float): offset of this resonance's own readout tone from the tone at
        f. NaN (default): it has no tone of its own and is driven by the tone
        at f. A resonance with its own tone takes its nonlinear state from
        that tone (which moves with f in a multitone sweep, and is fixed in
        a timestream).

    Returns:
    R (np.array, complex): the factor.
    """
    f = np.asarray(f, dtype = np.float64)
    y0 = Qr * (f - fr) / fr
    if a > 1e-9:
        if np.isfinite(df):
            off = Qr * df / fr
            y = get_y(y0 + off, float(a), bool(downward)) - off
        else:
            y = get_y(y0, float(a), bool(downward))
    else:
        y = y0
    return 1. - (amp / np.cos(phi)) * np.exp(1j * phi) / (1. + 2j * y)


def bg_factor(f, g0, tau, g1, f_ref):
    """
    Residual background: complex gain, linear amplitude slope (per MHz) and
    delay, about f_ref.
    """
    f = np.asarray(f, dtype = np.float64)
    return (g0 * (1 + g1 * (f - f_ref) / 1e6)
            * np.exp(-2j * np.pi * (f - f_ref) * tau))


def model(f, bg, res, f_ref, skip = None, downward = True):
    """
    N-pole sweep model.

    Parameters:
    f (np.array): frequencies in Hz.
    bg (dict): g0 (complex), tau, g1.
    res (list of dict): resonances (fr, Qr, amp, phi, a, optionally df).
    f_ref (float): background reference frequency.
    skip (int or None): index of a resonance to leave out.
    downward (bool): sweep direction.

    Returns:
    z (np.array, complex): the model.
    """
    z = bg_factor(f, bg['g0'], bg['tau'], bg['g1'], f_ref)
    for k, r in enumerate(res):
        if k != skip:
            z = z * res_factor(f, r['fr'], r['Qr'], r['amp'], r['phi'],
                               r['a'], downward, r.get('df', np.nan))
    return z


################################################################################
############################## Single-pole fit #################################
################################################################################
def kasa_circle(z, w = None):
    """
    Algebraic (Kasa) circle fit, optionally weighted.

    Parameters:
    z (np.array, complex): points.
    w (np.array or None): weights.

    Returns:
    c (complex): centre.
    r (float): radius.
    """
    x, y = z.real, z.imag
    w = np.ones_like(x) if w is None else w
    A = np.column_stack([x, y, np.ones_like(x)]) * w[:, None]
    b = (x ** 2 + y ** 2) * w
    sol, *_ = np.linalg.lstsq(A, b, rcond = None)
    c = sol[0] / 2 + 1j * sol[1] / 2
    r = np.sqrt(max(sol[2] + abs(c) ** 2, 0))
    return c, r


def robust_circle(z, n_iter = 4, clip = 4.):
    """
    Kasa circle fit with iterative clipping of outliers.

    Parameters:
    z (np.array, complex): points.
    n_iter (int): clipping iterations.
    clip (float): clip threshold in robust sigma.

    Returns:
    c (complex): centre.
    r (float): radius.
    keep (np.array of bool): points used.
    """
    keep = np.isfinite(z)
    c, r = kasa_circle(z[keep])
    for _ in range(n_iter):
        d = np.abs(z - c) - r
        s = 1.4826 * np.median(np.abs(d[keep] - np.median(d[keep]))) + 1e-15
        new = keep & (np.abs(d) < clip * s)
        if new.sum() < 10 or np.array_equal(new, keep):
            break
        keep = new
        c, r = kasa_circle(z[keep])
    return c, r, keep


def guess_resonator(f, z):
    """
    Initial guess for the gain-removed fine sweep from geometry alone: a
    robust algebraic circle; the resonance where the sweep moves fastest
    around the centre; the off-resonance point diametrically opposite; Qr
    from the angular speed there (d theta / df = 4 Qr / fr).

    Parameters:
    f (np.array): frequencies (ascending), Hz.
    z (np.array, complex): gain-removed fine sweep.

    Returns:
    p (dict): fr, Qr, amp, phi, a, g0, tau.
    """
    c, r, _ = robust_circle(z)
    th = np.unwrap(np.angle(z - c))
    n = max(3, len(f) // 100)
    dth = np.gradient(np.convolve(th, np.ones(n) / n, mode = 'same'), f)
    dth[:n] = 0
    dth[-n:] = 0
    i_r = int(np.argmax(np.abs(dth)))
    fr = f[i_r]
    span = f[-1] - f[0]
    Qr = float(np.clip(abs(dth[i_r]) * fr / 4, fr / span / 20,
                       fr / (np.median(np.diff(f)) * 3)))
    z_res = c + r * np.exp(1j * np.angle(z[i_r] - c))
    g0 = 2 * c - z_res
    q = 1 - z_res / g0          # = (amp / cos phi) e^{i phi}
    phi = float(np.clip(np.angle(q), -1.3, 1.3))
    amp = float(abs(q) * np.cos(phi))
    return dict(fr = fr, Qr = Qr, amp = amp, phi = phi, a = 0.0,
                g0 = complex(g0), tau = 0.0, g1 = 0.)


def fit_resonator(f, z, mask = None, fit_a = True, a_grid = (0., .3, .6),
                  downward = True):
    """
    Fit the gain-removed fine sweep to background x one nonlinear resonator
    with a robust (soft-L1) loss, from a geometric guess, trying several
    starting nonlinearities.

    Parameters:
    f (np.array): frequencies (ascending), Hz.
    z (np.array, complex): gain-removed fine sweep.
    mask (np.array of bool or None): points to fit. None: all.
    fit_a (bool): fit the nonlinearity.
    a_grid (tuple): starting values of a.
    downward (bool): sweep direction.

    Returns:
    p (dict): fr, Qr, amp, phi, a, g0, tau, g1, f_ref, nrmse, cost, success.

    Raises:
    RuntimeError: if every start failed.
    """
    f = np.asarray(f, float)
    z = np.asarray(z, complex)
    m = np.isfinite(z) if mask is None else (np.asarray(mask) & np.isfinite(z))
    fm, zm = f[m], z[m]
    p0 = guess_resonator(fm, zm)
    f_ref = p0['fr']
    scale = np.median(np.abs(zm - np.median(zm.real)
                             - 1j * np.median(zm.imag))) + 1e-30
    span = fm[-1] - fm[0]

    def pack(p):
        """Parameter vector of a dict."""
        return np.array([p['fr'], np.log(p['Qr']), p['amp'], p['phi'], p['a'],
                         p['g0'].real, p['g0'].imag, p['tau'] * 1e9, p['g1']])

    def unpack(v):
        """Parameter dict of a vector."""
        return dict(fr = v[0], Qr = float(np.exp(v[1])), amp = v[2],
                    phi = v[3], a = v[4], g0 = complex(v[5], v[6]),
                    tau = v[7] * 1e-9, g1 = v[8])

    def resid(v):
        """Scaled complex residual, as real vector."""
        q = unpack(v)
        mz = (bg_factor(fm, q['g0'], q['tau'], q['g1'], f_ref)
              * res_factor(fm, q['fr'], q['Qr'], q['amp'], q['phi'], q['a'],
                           downward))
        d = (zm - mz) / scale
        return np.concatenate([d.real, d.imag])

    lo = np.array([fm[0] - span, np.log(10), 1e-4, -1.5, 0,
                   -np.inf, -np.inf, -1e4, -10.])
    hi = np.array([fm[-1] + span, np.log(1e8), 1.5, 1.5,
                   3. if fit_a else 1e-12, np.inf, np.inf, 1e4, 10.])
    best = None
    for a_start in (a_grid if fit_a else (0.,)):
        v0 = np.clip(pack(dict(p0, a = a_start)), lo + 1e-12, hi - 1e-12)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fs = 1.4826 * np.median(np.abs(resid(v0))) + 1e-12
                sol = optimize.least_squares(
                    resid, v0, bounds = (lo, hi), loss = 'soft_l1',
                    f_scale = max(fs * 0.1, 1e-6), x_scale = 'jac',
                    max_nfev = 4000)
                fs = 1.4826 * np.median(np.abs(sol.fun)) + 1e-12
                sol = optimize.least_squares(
                    resid, sol.x, bounds = (lo, hi), loss = 'soft_l1',
                    f_scale = 3 * fs, x_scale = 'jac', max_nfev = 4000)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f'fit failed from a={a_start}: {e}')
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        raise RuntimeError('every resonator fit failed')
    p = unpack(best.x)
    r = best.fun[:len(fm)] + 1j * best.fun[len(fm):]
    p.update(f_ref = float(f_ref), cost = float(best.cost),
             success = bool(best.success),
             nrmse = float(np.sqrt(np.mean(np.abs(r) ** 2)) * scale
                           / np.sqrt(np.mean(np.abs(zm) ** 2))))
    return p


################################################################################
################################## Inversion ###################################
################################################################################
def derived(p):
    """
    Derived quantities of one resonance: kappa, beta, pole p0, and the
    circle centre and radius in the normalised frame (off-resonance = 1).

    Parameters:
    p (dict): fr, Qr, amp, phi, a.

    Returns:
    d (dict): kappa, beta, p0, qhat, center, radius.
    """
    qhat = (p['amp'] / np.cos(p['phi'])) * np.exp(1j * p['phi'])
    kappa = qhat * p['fr'] / (2j * p['Qr'])
    beta = p['a'] * p['fr'] / (p['Qr'] * abs(qhat) ** 2)
    p0 = p['fr'] + 1j * p['fr'] / (2 * p['Qr'])
    return dict(kappa = kappa, beta = beta, p0 = p0, qhat = qhat,
                center = 1 - qhat / 2, radius = abs(qhat) / 2)


def invert(f_tone, R, p):
    """
    Full inversion of normalised samples taken at a fixed tone.

    Parameters:
    f_tone (float or np.array): tone frequency of each sample, Hz.
    R (np.array, complex): normalised samples (off-resonance = 1).
    p (dict): resonance parameters.

    Returns:
    xc (np.array, complex): x + i delta(fr / 2 Qr) / ft, referred to the tone.
    """
    d = derived(p)
    w = 1 - np.asarray(R)
    p_bare = f_tone - d['kappa'] / w + d['beta'] * np.abs(w) ** 2
    return (p_bare - d['p0']) / f_tone


def _project(R, d):
    """Samples projected radially onto the model circle."""
    v = np.asarray(R) - d['center']
    return d['center'] + d['radius'] * v / np.abs(v)


def hybrid_x(f_tone, R, p):
    """
    Default x: the exact linear inversion of each sample plus the nonlinear
    energy term evaluated on the sample projected radially onto the model
    circle, so radial (amplifier) noise does not enter x through it.

    Parameters:
    f_tone (float or np.array): tone frequency, Hz.
    R (np.array, complex): normalised samples.
    p (dict): resonance parameters.

    Returns:
    x (np.array): fractional frequency shift, referred to the tone.
    """
    d = derived(p)
    R = np.asarray(R)
    lin = f_tone - d['kappa'] / (1 - R)
    p_bare = lin + d['beta'] * np.abs(1 - _project(R, d)) ** 2
    return ((p_bare - d['p0']) / f_tone).real


def amp_phase(R, p, theta_offset = None):
    """
    Amplitude and phase about the model circle centre (normalised frame),
    rotated by theta_offset (None: so the samples' median is at theta = 0).

    Parameters:
    R (np.array, complex): normalised samples.
    p (dict): resonance parameters.
    theta_offset (float or None): rotation, rad.

    Returns:
    A (np.array): |R - centre|.
    theta (np.array): angle, rad.
    theta_offset (float): rotation used.
    radius (float): model circle radius.
    """
    d = derived(p)
    zc = np.asarray(R) - d['center']
    if theta_offset is None:
        med = np.median(zc.real) + 1j * np.median(zc.imag)
        theta_offset = float(np.angle(med))
    zc = zc * np.exp(-1j * theta_offset)
    return np.abs(zc), np.angle(zc), float(theta_offset), d['radius']


def model_angle(R, p):
    """
    Angle of normalised samples about the model circle centre: 0 at the
    resonance point, +-pi at the off-resonance point.
    """
    d = derived(p)
    return np.angle(-(np.asarray(R) - d['center']) / (1 - d['center']))


################################################################################
################################## N-pole fit ##################################
################################################################################
_NB, _NR = 4, 5          # background parameters, parameters per resonance


def _unpack(v, n, dfs):
    """Background and resonance dicts of a parameter vector."""
    bg = dict(g0 = complex(v[0], v[1]), tau = v[2] * 1e-9, g1 = v[3])
    res = []
    for k in range(n):
        q = v[_NB + _NR * k: _NB + _NR * (k + 1)]
        res.append(dict(fr = q[0], Qr = float(np.exp(q[1])), amp = q[2],
                        phi = q[3], a = q[4], df = dfs[k]))
    return bg, res


def _pack(bg, res):
    """Parameter vector of background and resonance dicts."""
    v = [bg['g0'].real, bg['g0'].imag, bg['tau'] * 1e9, bg['g1']]
    for r in res:
        v += [r['fr'], np.log(r['Qr']), r['amp'], r['phi'], r['a']]
    return np.array(v, float)


def local_noise(z, half = 15):
    """
    Noise per real component at every sweep point, from second differences
    in a sliding window (near resonance the resonator's own jitter during
    the sweep adds to the readout noise, often by several times).

    Parameters:
    z (np.array, complex): sweep (ascending frequency).
    half (int): half width of the window, points.

    Returns:
    sigma (np.array): per point.
    """
    from scipy.ndimage import median_filter
    d2 = np.abs(np.diff(z, 2))
    d2 = np.r_[d2[0], d2, d2[-1]]
    # |d2| of complex white noise: Rayleigh, median 1.1774 sqrt(6) sigma
    s = median_filter(d2, size = 2 * half + 1, mode = 'nearest') \
        / (1.1774 * np.sqrt(6))
    return np.maximum(s, 0.2 * np.median(s) + 1e-30)


def sweep_noise(z):
    """
    Noise per sweep point from second differences (independent of any
    model).

    Parameters:
    z (np.array, complex): sweep.

    Returns:
    sigma (float): noise per real component.
    """
    d2 = np.diff(z, 2)
    return float(1.4826 * np.median(np.abs(np.r_[d2.real, d2.imag]))
                 / np.sqrt(6))


def fit_multi(f, z, bg0, res0, f_ref, fit_a = True, downward = True,
              target = 0):
    """
    Robust least-squares fit of the N-pole model from a starting point.

    Parameters:
    f (np.array): frequencies (ascending), Hz.
    z (np.array, complex): gain-removed fine sweep.
    bg0 (dict), res0 (list of dict): start.
    f_ref (float): background reference frequency.
    fit_a (bool): fit the nonlinearities.
    downward (bool): sweep direction.
    target (int): index of the target (bounded to the window).

    Returns:
    bg (dict), res (list of dict), info (dict: cost, rss, success, resid).
    """
    n = len(res0)
    dfs = [r.get('df', np.nan) for r in res0]
    span = f[-1] - f[0]
    scale = np.median(np.abs(z - np.median(z.real)
                             - 1j * np.median(z.imag))) + 1e-30

    def resid(v):
        """Scaled complex residual, as real vector."""
        bg, res = _unpack(v, n, dfs)
        d = (z - model(f, bg, res, f_ref, downward = downward)) / scale
        return np.concatenate([d.real, d.imag])

    lo = [-np.inf, -np.inf, -1e4, -10.]
    hi = [np.inf, np.inf, 1e4, 10.]
    for k in range(n):
        # the target stays near the window; neighbors may sit outside it
        w = 1. if k == target else 3.
        amax = 3. if k == target else 1.5
        lo += [f[0] - w * span, np.log(100.), 1e-4, -1.5, 0.]
        hi += [f[-1] + w * span, np.log(1e8), 1.5, 1.5,
               amax if fit_a else 1e-12]
    lo, hi = np.array(lo), np.array(hi)
    eps = 1e-9 * np.where(np.isfinite(hi - lo), np.abs(hi - lo), 1.)
    v0 = np.clip(_pack(bg0, res0), lo + eps, hi - eps)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fs = 1.4826 * np.median(np.abs(resid(v0))) + 1e-12
        sol = optimize.least_squares(
            resid, v0, bounds = (lo, hi), loss = 'soft_l1',
            f_scale = max(fs * 0.1, 1e-6), x_scale = 'jac', max_nfev = 3000)
        fs = 1.4826 * np.median(np.abs(sol.fun)) + 1e-12
        sol = optimize.least_squares(
            resid, sol.x, bounds = (lo, hi), loss = 'soft_l1',
            f_scale = 3 * fs, x_scale = 'jac', max_nfev = 3000)
    bg, res = _unpack(sol.x, n, dfs)
    r = (sol.fun[:len(f)] + 1j * sol.fun[len(f):]) * scale
    return bg, res, dict(cost = float(sol.cost),
                         rss = float(np.sum(np.abs(r) ** 2)),
                         success = bool(sol.success), resid = r)


def _speed_peaks(f, z, min_rel = 0.15):
    """Frequencies and heights of local maxima of the smoothed |dz/df|."""
    n = max(3, len(f) // 100)
    zs = np.convolve(z, np.ones(n) / n, mode = 'same')
    sp = np.abs(np.gradient(zs, f))
    sp[:n] = 0
    sp[-n:] = 0
    pk, _ = signal.find_peaks(sp, prominence = min_rel * sp.max())
    return f[pk], sp[pk]


def _candidates(f, z, res, info, target):
    """Starting positions for one more resonance: speed peaks not yet
    fitted, the largest residual, and just outside each window edge."""
    t = res[target]
    lw = t['fr'] / t['Qr']
    pf, _ = _speed_peaks(f, z)
    c = [x for x in pf
         if all(abs(x - r['fr']) > 0.3 * r['fr'] / r['Qr'] for r in res)]
    rs = np.abs(np.convolve(info['resid'], np.ones(9) / 9, mode = 'same'))
    c.append(f[int(np.argmax(rs[5:-5])) + 5])
    c += [f[0] - 0.7 * lw, f[-1] + 0.7 * lw]
    out = []
    for x in c:
        if all(abs(x - y) > 0.2 * lw for y in out):
            out.append(float(x))
    return out


def _add_starts(f, z, bg, res, info, target, known_f = ()):
    """Starting points (bg, res) with one more resonance."""
    t = res[target]
    starts = []
    for c in list(known_f) + _candidates(f, z, res, info, target):
        i = int(np.clip(np.searchsorted(f, c), 0, len(f) - 1))
        depth = float(np.clip(abs(info['resid'][i]) / (abs(bg['g0']) + 1e-30)
                              * 2, 0.02, 0.8))
        starts.append((bg, res + [dict(fr = c, Qr = t['Qr'], amp = depth,
                                       phi = 0., a = 0.)]))
    # two dips inside the window: also start with the poles on the two
    # speed peaks (the single fit may have locked onto the blend)
    pf, sp = _speed_peaks(f, z)
    if len(pf) >= 2:
        o = np.argsort(-sp)[:2]
        tt = dict(t, fr = pf[o[0]], amp = min(t['amp'], 0.8))
        starts.append((bg, [dict(r) for r in res[:target]] + [tt]
                       + res[target + 1:]
                       + [dict(fr = pf[o[1]], Qr = t['Qr'], amp = 0.3,
                               phi = 0., a = 0.)]))
    return starts


def _contrib(f, bg, r):
    """Largest change one resonance makes to |z| over the window."""
    R = res_factor(f, r['fr'], r['Qr'], r['amp'], r['phi'], r['a'])
    return float(np.max(np.abs(R - 1)) * abs(bg['g0']))


def _accept_extra(f, sigma, fit_n, fit_n1, target, thr = None):
    """
    Accept the (N+1)-pole fit over the N-pole fit? All of:
      - chi2 improves by a factor >= 2 and by > 200 (sigma from second
        differences);
      - the new pole is resolved and at the window: linewidth < window span
        and centre inside the window or within 1.5 of its own linewidths of
        an edge (broad poles further out only stand in for background
        curvature);
      - it is significant: amp >= 0.05 and contribution > 20 sigma (tiny
        poles only patch the lineshape, e.g. near a bifurcation jump);
      - it is not on top of the target (> 0.15 target linewidth apart): two
        coincident poles only reshape one line ('double_ambiguous').

    Returns:
    accept (bool), reason (dict), coincident (bool).
    """
    thr = thr or {}
    chi = fit_n[2]['rss'] / sigma ** 2
    chi1 = fit_n1[2]['rss'] / sigma ** 2
    bg1, res1 = fit_n1[0], fit_n1[1]
    new, t = res1[-1], res1[target]
    span, mid = f[-1] - f[0], 0.5 * (f[0] + f[-1])
    lw, lwt = new['fr'] / new['Qr'], t['fr'] / t['Qr']
    improve = (chi / max(chi1, 1e-30) >= thr.get('ratio', 2.)
               and chi - chi1 > thr.get('dchi', 200.))
    resolved = (lw < span and abs(new['fr'] - mid)
                < span / 2 + thr.get('edge_lw', 1.5) * lw)
    deep = (new['amp'] >= thr.get('amp_min', 0.05)
            and _contrib(f, bg1, new) > thr.get('depth_sigma', 20.) * sigma)
    apart = abs(new['fr'] - t['fr']) > 0.15 * lwt
    kind = ('resonance' if improve and resolved and deep and apart else
            'none' if not improve else
            'background' if not resolved else
            'weak' if not deep else 'coincident')
    reason = dict(chi = chi, chi1 = chi1, new_fr = new['fr'],
                  new_Qr = new['Qr'], new_amp = new['amp'], kind = kind)
    return kind == 'resonance', reason, kind == 'coincident'


def _target_index(res, ft):
    """The resonance this tone reads: least detuning in its own
    linewidths."""
    return int(np.argmin([abs(ft - r['fr']) / (r['fr'] / r['Qr'])
                          for r in res]))


def _with_tone(res, k, tones, tones_ts, ft_sweep):
    """Give resonance k the readout tone of another row within 2 of its
    linewidths, if there is one (its sweep and timestream tones)."""
    r = dict(res[k], tone = np.nan, tone_ts = np.nan, df = np.nan)
    if tones is not None and len(tones):
        d = np.abs(tones - r['fr'])
        i = int(np.argmin(d))
        if d[i] < 2 * r['fr'] / r['Qr']:
            r['tone'] = float(tones[i])
            r['tone_ts'] = float(tones_ts[i]) if tones_ts is not None \
                else float(tones[i])
            r['df'] = r['tone'] - ft_sweep
    out = list(res)
    out[k] = r
    return out


def decision_code(decision):
    """
    Integer code of a per-row decision.

    Parameters:
    decision (str or int): 'auto', 'single', 'two', 'three', 'four',
        'reject', 'keep', an int count (1 to ``NMAX``), or a code.

    Returns:
    code (int): 0 auto, 1 single, 2-NMAX that many resonances, -1 reject,
        -2 keep (auto, but never rejected automatically).
    """
    if isinstance(decision, str):
        return DECISIONS[decision]
    return int(decision)


def calibrate(ff, zf_rmv, ft, fres_all = (), ft_sweep = None, tones = None,
              tones_ts = None, decision = 'auto', max_extra = 0,
              known_margin_lw = 3., fit_a = True, thr = None,
              correct = True, fit_span_lw = None, fit_range = None):
    """
    Calibrate one row: fit the gain-removed fine sweep with the target and
    any listed or unlisted resonances near it, then check the result.

    Parameters:
    ff (np.array): fine sweep frequencies, Hz (any order).
    zf_rmv (np.array, complex): fine sweep with the coarse gain removed.
    ft (float): timestream tone frequency, Hz.
    fres_all (array-like): every listed resonance. Those within the window
        plus ``known_margin_lw`` target linewidths are fitted as neighbors
        (the closest to ft is taken to be the target's own entry). The
        linewidth used here is held between 1/20 and 1/6 of the window
        span, so the margin is at most half the span, and at most
        ``MAX_LISTED`` neighbors (the closest) are fitted: a failed single
        fit (Qr at its bound of 10) once pulled in every resonance within
        180 MHz and never finished.
    ft_sweep (float or None): this row's tone at the sweep centre. None:
        the middle of the fine sweep.
    tones (array-like or None): sweep-centre tones of every row of the tone
        set (this row's own is ignored). A neighbor with a tone takes its
        nonlinear state from it, and is a "driven neighbor".
    tones_ts (array-like or None): the timestream tones of the same rows,
        in the order of ``tones``. None: as ``tones``.
    decision (str or int): see ``decision_code``. 'single' (1) fits the
        target only; a count n >= 2 (up to ``NMAX``) fits exactly that
        many resonances: the n - 1 listed neighbors closest to the tone
        first, then the best unlisted candidates, accepted or not (fewer
        only if a fit fails). The review window sets a count. ('reject',
        stored by older versions, marks the row rejected; 'keep' is
        auto.)
    max_extra (int): most unlisted resonances searched for (auto). Default
        0: on real sweeps an extra pole was nearly always one line split in
        two to absorb a lineshape the model misses, which the lineshape
        correction now absorbs (and the split gave wrong timestream x).
        A double is marked by hand (decision 2).
    known_margin_lw (float): see ``fres_all``.
    fit_a (bool): fit the nonlinearities.
    thr (dict or None): thresholds for accepting unlisted resonances
        (``_accept_extra``).
    correct (bool): fit the lineshape correction (``fit_correction``).
    fit_span_lw (float or None): fit only within this many linewidths
        of the tone (the fit window; the linewidth
        from a first fit of the whole sweep). The model, the lineshape
        correction (held at its end values outside, so it cannot take in
        a neighbor beyond the window) and the checks all use the window
        only; listed neighbors are those in or near it. None or <= 0
        (default): the whole sweep. The window is the correction table's
        range (``fit_window``).
    fit_range (tuple or None): (lo, hi), Hz: fit only the sweep in this
        range, e.g. one drawn by hand, in place of ``fit_span_lw``. Used
        as ``fit_span_lw`` is (model, correction and checks). None, or a
        range with fewer than 30 points: not used.

    Returns:
    cal (dict): bg, res (list of dict, each with kind, tone, tone_ts),
        target (index), f_ref, ft, ft_sweep, n_listed, n_extra, sigma,
        chi2 (per N tried), fit_single (single-pole fit), tests (unlisted
        candidates tried), decision (code), fit (the target's parameters
        with the rest folded into g0 at ft), corr (lineshape correction
        table, ``fit_correction``, or None), flags (name: (value, bad)),
        notes (list of str), status ('ok', 'flagged' or 'rejected').
    """
    code = decision_code(decision)
    ff = np.asarray(ff, float)
    o = np.argsort(ff)
    ff, zr = ff[o], np.asarray(zf_rmv, complex)[o]
    mid, half = 0.5 * (ff[0] + ff[-1]), 0.5 * (ff[-1] - ff[0])
    if ft_sweep is None or not (ff[0] < ft_sweep < ff[-1]):
        ft_sweep = mid
    ft_sweep = float(ft_sweep)
    if tones is not None:
        tones = np.asarray(tones, float)
        tones_ts = tones if tones_ts is None else np.asarray(tones_ts, float)
        mine = np.abs(tones - ft_sweep) > half / 50
        tones, tones_ts = tones[mine], tones_ts[mine]
    notes = []
    sigma = sweep_noise(zr)
    p1 = fit_resonator(ff, zr, fit_a = fit_a)
    drawn = None
    if fit_range is not None:
        lo, hi = sorted(float(v) for v in fit_range)
        drawn = (ff >= lo) & (ff <= hi)
        if drawn.sum() < 30:
            notes.append(f'fit range {lo:.0f}-{hi:.0f} Hz has '
                         f'{drawn.sum()} points (< 30): not used')
            drawn = None
    if drawn is not None:
        # the range given (e.g. drawn by hand) replaces the window
        if drawn.sum() < len(ff):
            notes.append(f'model fitted over {drawn.sum()} of {len(ff)} '
                         'points (fit range given)')
            ff, zr = ff[drawn], zr[drawn]
            mid, half = 0.5 * (ff[0] + ff[-1]), 0.5 * (ff[-1] - ff[0])
            p1 = fit_resonator(ff, zr, fit_a = fit_a)
    elif fit_span_lw is not None and np.isfinite(fit_span_lw) and \
            fit_span_lw > 0:
        # fit over a narrower span around the tone (where the timestream is,
        # on the resonance it reads): the off-resonance sweep and any
        # neighbor beyond it are left out of the model, the correction and
        # the checks. The whole-sweep fit may sit on a neighbor, or be
        # pulled wide by one, so only its linewidth is used, and the
        # window is sized again from each fit inside it until it stops
        # shrinking
        ff_all, zr_all = ff, zr
        win = np.ones(len(ff), bool)
        for _ in range(4):
            lw_1 = p1['fr'] / p1['Qr']
            lo, hi = ft - fit_span_lw * lw_1, ft + fit_span_lw * lw_1
            new = (ff_all >= lo) & (ff_all <= hi)
            if new.sum() < 30 or np.array_equal(new, win) or \
                    new.sum() >= win.sum() and win.sum() < len(ff_all):
                break
            win = new
            p1 = fit_resonator(ff_all[win], zr_all[win], fit_a = fit_a)
        if win.sum() < len(ff_all):
            ff, zr = ff_all[win], zr_all[win]
            mid, half = 0.5 * (ff[0] + ff[-1]), 0.5 * (ff[-1] - ff[0])
            notes.append(f'model fitted over {win.sum()} of {len(win)} '
                         f'points (fit_span_lw = {fit_span_lw:g})')
    f_ref = p1['f_ref']
    bg = dict(g0 = p1['g0'], tau = p1['tau'], g1 = p1['g1'])
    res = [dict(fr = p1['fr'], Qr = p1['Qr'], amp = p1['amp'],
                phi = p1['phi'], a = p1['a'], kind = 0, tone = np.nan,
                tone_ts = np.nan, df = np.nan)]
    r1 = zr - model(ff, bg, res, f_ref)
    best = (bg, res, dict(cost = p1['cost'], rss = float(np.sum(np.abs(r1)
                                                                ** 2)),
                          success = p1['success'], resid = r1))
    chi2 = {1: best[2]['rss'] / sigma ** 2}
    target = 0

    def fit_from(starts, kind):
        """
        Best fit over starting points that add one resonance (of this kind)
        to the current best: each start's first resonances are the current
        ones, in order, so their bookkeeping carries over by index.
        """
        prev = best[1]
        fits = []
        for b, r in starts:
            r = _with_tone(r, len(r) - 1, tones, tones_ts, ft_sweep)
            try:
                bg_, res_, info_ = fit_multi(ff, zr, b, r, f_ref, fit_a,
                                             target = target)
            except Exception as e:  # noqa: BLE001
                warnings.warn(f'N-pole fit failed: {e}')
                continue
            for k, q in enumerate(res_):
                src = prev[k] if k < len(prev) else r[-1]
                q.update(kind = src['kind'] if k < len(prev) else kind,
                         tone = src['tone'], tone_ts = src['tone_ts'])
            fits.append((bg_, res_, info_))
        if not fits:
            return None
        return min(fits, key = lambda q: q[2]['cost'])

    # listed neighbors: the list gives the count, the data the details
    span_fit = ff[-1] - ff[0]
    lw1 = float(np.clip(p1['fr'] / p1['Qr'], span_fit / 20, span_fit / 6))
    fres_all = np.asarray(fres_all, float)
    i_t = int(np.argmin(np.abs(fres_all - ft))) if len(fres_all) else -1
    listed = [float(x) for i, x in enumerate(fres_all)
              if i != i_t and abs(x - mid) < half + known_margin_lw * lw1]
    if len(listed) > MAX_LISTED:
        notes.append(f'{len(listed)} listed neighbors in the window: only '
                     f'the {MAX_LISTED} closest fitted')
        listed = sorted(listed, key = lambda x: abs(x - mid))[:MAX_LISTED]
    if code >= 2 and len(listed) > code - 1:
        # a count is exact: only the listed neighbors closest to the tone
        # that fit in it
        listed = sorted(listed, key = lambda x: abs(x - ft))[:code - 1]
    n_listed = 0
    if code != DECISIONS['single']:
        for fk in listed:
            fit = fit_from(_add_starts(ff, zr, *best, target,
                                       known_f = [fk]), 1)
            if fit is None:
                continue
            best = fit
            n_listed += 1
            target = _target_index(best[1], ft)
        if n_listed:
            notes.append(f'{n_listed} listed neighbor(s) fitted at '
                         f'{np.round(listed, 0).tolist()} Hz')
            chi2[1 + n_listed] = best[2]['rss'] / sigma ** 2
    # unlisted resonances. Not next to a driven neighbor: there the
    # remaining structure comes from two-tone effects, which extra poles
    # absorb wrongly (in simulation 4-9 % errors became 40-200 %)
    t0 = best[1][target]
    lw0 = t0['fr'] / t0['Qr']
    driven_near = [r for k, r in enumerate(best[1]) if k != target
                   and np.isfinite(r['tone'])
                   and abs(r['fr'] - t0['fr']) < 4 * lw0]
    n_force = code if code >= 2 else None
    n_extra, ambiguous, tests = 0, False, []
    if code != DECISIONS['single']:
        n_max = (n_force - 1 - n_listed) if n_force else \
            (0 if driven_near else max_extra)
        if driven_near and not n_force:
            notes.append('driven neighbor near: no search for unlisted '
                         'resonances')
        for _ in range(max(n_max, 0)):
            cand = fit_from(_add_starts(ff, zr, *best, target), 2)
            if cand is None:
                break
            ok, why, amb = _accept_extra(ff, sigma, best, cand, target, thr)
            tests.append(why)
            ambiguous |= amb
            if not (ok or n_force):
                break
            if n_force and not ok:
                cand[1][-1]['kind'] = 3
            best = cand
            n_extra += 1
            target = _target_index(best[1], ft)
            chi2[1 + n_listed + n_extra] = best[2]['rss'] / sigma ** 2
            new = best[1][-1]
            notes.append(f"{'forced' if not ok else 'unlisted'} resonance "
                         f"fitted at {new['fr']:.0f} Hz (Qr {new['Qr']:.0f}, "
                         f"amp {new['amp']:.3f})")
    bg, res, info = best
    # an unlisted pole that ended up closest to the tone took over as the
    # target (the first-fitted pole becomes a neighbor): one line split in
    # two, or a real double; flagged as an unlisted resonance either way
    took_over = res[target]['kind'] in (2, 3)
    if took_over:
        notes.append('an unlisted pole took over as the target: one line '
                     'split in two (lineshape the single model misses) or a '
                     'double: check')
    for k, r in enumerate(res):
        if k == target:
            r['kind'] = 0
        elif r['kind'] == 0:
            r['kind'] = 1
    cal = dict(bg = bg, res = res, target = target, f_ref = f_ref,
               ft = float(ft), ft_sweep = ft_sweep, n_listed = n_listed,
               n_extra = n_extra, sigma = sigma, chi2 = chi2,
               fit_single = p1, tests = tests, decision = code)
    cal['fit'] = target_params(cal, ft)
    cal['corr'] = None
    if correct:
        try:
            cal['corr'] = fit_correction(ff, zr, cal)
        except Exception as e:  # noqa: BLE001
            notes.append(f'lineshape correction failed: {e}')
    else:
        # no correction: a table of zeros (changes nothing) over the
        # points fitted, so the fit range is kept with the row
        # (``fit_window``)
        cal['corr'] = _zero_correction(ff, cal)
        notes.append('lineshape correction off')
    flags = sweep_flags(ff, zr, ft, cal, info)
    # an accepted unlisted pole more than a target linewidth outside the
    # sweep is kept (it absorbs background curvature) but is not a
    # resonance the row reads: note it only
    t = res[target]
    lwt = t['fr'] / t['Qr']
    extras = [r for r in res if r['kind'] in (2, 3)]
    inside = [r for r in extras if abs(r['fr'] - mid) < half + lwt]
    if len(extras) > len(inside):
        notes.append(f'{len(extras) - len(inside)} unlisted pole(s) outside '
                     'the sweep (background stand-in)')
    flags['extra_resonance'] = (n_extra, (len(inside) > 0 or took_over)
                                and code in (0, -2))
    flags['double_ambiguous'] = (ambiguous, ambiguous and n_extra == 0)
    # a neighbor with its own tone within 3 target linewidths: its state
    # changes during the multitone sweep in ways a static factor cannot
    # follow; no single-row option was reliable in simulation
    dn = [r for k, r in enumerate(res) if k != target
          and np.isfinite(r['tone']) and abs(r['fr'] - t['fr']) < 3 * lwt]
    flags['driven_neighbor'] = (len(dn), len(dn) > 0)
    # any model with more than one resonance (listed, unlisted, forced or
    # a background stand-in) gets a look
    flags['multi_resonance'] = (len(res), len(res) > 1)
    cal['flags'] = flags
    if code == DECISIONS['reject']:
        notes.append('rejected by decision')
    cal['notes'] = notes
    bad = [k for k, (v, b) in flags.items() if b]
    # Nothing is rejected automatically (a bifurcated row is flagged): a
    # row that cannot be recovered is marked bad by hand. 'reject' is only
    # a stored decision from before
    rejected = code == DECISIONS['reject']
    cal['status'] = 'rejected' if rejected else 'flagged' if bad else 'ok'
    return cal

def fit_window(corr, ft, res, target):
    """
    The frequencies a row was fitted over: the lineshape correction
    table's range (``calibrate``'s fit window, or the whole sweep). With
    the correction off the table is zeros over the same range.

    Parameters:
    corr (np.array or None): the correction table (``to_table``).
    ft (float): the tone, Hz.
    res (np.array): ``pole_res`` of the row.
    target (int): ``pole_target``.

    Returns:
    lo, hi (float): the window, Hz; NaN if the row has no table.
    """
    if corr is None or target < 0:
        return np.nan, np.nan
    corr = np.asarray(corr, float)
    t = np.asarray(res, float)[int(target)]
    if not (np.all(np.isfinite(corr)) and np.isfinite(t[:2]).all()):
        return np.nan, np.nan
    lw = t[0] / t[1]
    return float(ft + lw * corr[0, 0]), float(ft + lw * corr[-1, 0])


def target_params(cal, ft):
    """
    The target's parameters for a fixed tone ft, with the background and
    every other resonance folded into a constant gain g0 (a neighbor with
    its own tone at its timestream tone).

    Parameters:
    cal (dict): ``calibrate`` output (or ``from_table``).
    ft (float): tone frequency, Hz.

    Returns:
    p (dict): fr, Qr, amp, phi, a, g0 (complex).
    """
    res = []
    for k, r in enumerate(cal['res']):
        r = dict(r)
        r['df'] = (r['tone_ts'] - ft) if (k != cal['target'] and
                                          np.isfinite(r.get('tone_ts',
                                                            np.nan))) \
            else np.nan
        res.append(r)
    g = model(np.array([ft], float), cal['bg'], res, cal['f_ref'],
              skip = cal['target'])[0]
    t = cal['res'][cal['target']]
    return dict(fr = t['fr'], Qr = t['Qr'], amp = t['amp'], phi = t['phi'],
                a = t['a'], g0 = complex(g))


def fit_correction(ff, zr, cal):
    """
    Lineshape correction: the sweep's ratio to the model,
    q(f) = z(f) / model(f) - 1, smoothed by a cubic smoothing spline
    weighted by the local sweep noise (smoothing by generalized
    cross-validation), tabulated on NQ points.

    Parameters:
    ff (np.array): sweep frequencies (ascending), Hz.
    zr (np.array, complex): gain-removed sweep.
    cal (dict): calibration (``calibrate`` so far, or ``from_table``).

    Returns:
    table (np.array): (NQ, 3): u = (f - ft) / lw (target linewidth),
        Re q, Im q.
    """
    from scipy.interpolate import make_smoothing_spline
    ff = np.asarray(ff, float)
    zr = np.asarray(zr, complex)
    t = cal['res'][cal['target']]
    lw = t['fr'] / t['Qr']
    mz = sweep_model(ff, cal, corrected = False)
    ok = np.isfinite(zr) & np.isfinite(mz) & (np.abs(mz) > 0)
    q = zr[ok] / mz[ok] - 1
    w = 1 / (local_noise(zr[ok]) / np.abs(mz[ok])) ** 2
    w = w / np.mean(w)
    # u in target linewidths: the GCV choice is reliable on that scale
    u = (ff[ok] - cal['ft']) / lw
    ug = np.linspace(u[0], u[-1], NQ)
    return np.c_[ug, make_smoothing_spline(u, q.real, w = w)(ug),
                 make_smoothing_spline(u, q.imag, w = w)(ug)]


def _zero_correction(ff, cal):
    """
    A correction table of zeros over the sweep fitted (no correction,
    but the fit range is kept: ``fit_window``).

    Parameters:
    ff (np.array): the frequencies fitted (ascending), Hz.
    cal (dict): calibration so far (target, res, ft).

    Returns:
    table (np.array): (NQ, 3) as ``fit_correction``, q = 0.
    """
    t = cal['res'][cal['target']]
    lw = t['fr'] / t['Qr']
    ug = np.linspace((ff[0] - cal['ft']) / lw, (ff[-1] - cal['ft']) / lw, NQ)
    return np.c_[ug, np.zeros(NQ), np.zeros(NQ)]


def correction(table, u):
    """
    The lineshape correction q at u = (f - ft) / lw (end values beyond the
    table).

    Parameters:
    table (np.array or None): ``fit_correction`` output.
    u (np.array): normalised frequencies.

    Returns:
    q (np.array, complex): zeros if table is None.
    """
    u = np.asarray(u, float)
    if table is None:
        return np.zeros(u.shape, complex)
    t = np.asarray(table, float)
    return np.interp(u, t[:, 0], t[:, 1]) + 1j * np.interp(u, t[:, 0],
                                                            t[:, 2])


def _has_corr(cal):
    """True if the calibration has a usable correction table."""
    c = cal.get('corr')
    return c is not None and np.all(np.isfinite(np.asarray(c, float)))


def apply(cal, zt_rmv, ft = None, theta_offset = None, n_iter = 3):
    """
    Apply a calibration to a timestream with the coarse gain removed.

    Parameters:
    cal (dict): ``calibrate`` output (or ``from_table``).
    zt_rmv (np.array, complex): timestream, coarse gain removed.
    ft (float or None): tone frequency (cal['ft'] if None).
    theta_offset (float or None): see ``amp_phase``.
    n_iter (int): iterations on the swept-equivalent frequency of each
        sample, with a lineshape correction (module docstring).

    Returns:
    out (dict): x (hybrid), x_bare, xi, xc (complex), A, theta,
        theta_offset, radius, R (normalised samples, corrected).
    """
    ft = cal['ft'] if ft is None else float(ft)
    p = target_params(cal, ft)
    z = np.asarray(zt_rmv, complex)
    R = z / p['g0']
    xc = invert(ft, R, p)
    if _has_corr(cal):
        t = cal['res'][cal['target']]
        lw = t['fr'] / t['Qr']
        for _ in range(n_iter):
            u = -xc.real * ft / lw
            R = z / (p['g0'] * (1 + correction(cal['corr'], u)))
            xc = invert(ft, R, p)
    A, th, off, rad = amp_phase(R, p, theta_offset)
    return dict(x = hybrid_x(ft, R, p), x_bare = xc.real, xi = xc.imag,
                xc = xc, A = A, theta = th, theta_offset = off,
                radius = rad, R = R)


def sweep_inversion(ff, zf_rmv, cal):
    """
    Invert each sweep point at its own frequency, as if it were a tone
    (ideally x = 0 everywhere): the sweep's self-consistency.

    Parameters:
    ff (np.array): sweep frequencies, Hz.
    zf_rmv (np.array, complex): gain-removed sweep.
    cal (dict): ``calibrate`` output (or ``from_table``).

    Returns:
    xc (np.array, complex): complex x of each sweep point.
    """
    res = [dict(r, df = (r['tone'] - cal['ft_sweep'])
                if np.isfinite(r.get('tone', np.nan)) else np.nan)
           for r in cal['res']]
    ff = np.asarray(ff, float)
    others = model(ff, cal['bg'], res, cal['f_ref'], skip = cal['target'])
    t = cal['res'][cal['target']]
    if _has_corr(cal):
        others = others * (1 + correction(cal['corr'], (ff - cal['ft'])
                                          / (t['fr'] / t['Qr'])))
    return invert(ff, np.asarray(zf_rmv) / others, t)


def sweep_model(ff, cal, corrected = True):
    """
    The fitted N-pole model at sweep frequencies (gain-removed frame), with
    the lineshape correction if the calibration has one and ``corrected``.
    """
    ff = np.asarray(ff, float)
    res = [dict(r, df = (r['tone'] - cal['ft_sweep'])
                if np.isfinite(r.get('tone', np.nan)) else np.nan)
           for r in cal['res']]
    m = model(ff, cal['bg'], res, cal['f_ref'])
    if corrected and _has_corr(cal):
        t = cal['res'][cal['target']]
        m = m * (1 + correction(cal['corr'], (ff - cal['ft'])
                                / (t['fr'] / t['Qr'])))
    return m


def sweep_flags(ff, zr, ft, cal, info):
    """
    Checks of the fit that decide whether a row needs a look.

    Parameters:
    ff, zr: sweep (ascending) and gain-removed sweep.
    ft (float): tone.
    cal (dict): the calibration so far.
    info (dict): the fit's info (resid, success).

    Returns:
    flags (dict): name: (value, bad).
    """
    t = cal['res'][cal['target']]
    lw = t['fr'] / t['Qr']
    span = ff[-1] - ff[0]
    flags = {}
    nrmse = float(np.sqrt(np.mean(np.abs(info['resid']) ** 2)
                          / np.mean(np.abs(zr) ** 2)))
    flags['fit_failed'] = (not info['success'], not info['success'])
    # the pole model alone, with or without a lineshape correction: the
    # correction can follow a sweep the model misses entirely
    flags['nrmse'] = (nrmse, nrmse > 0.02)
    # largest miss of the pole model alone within 2 linewidths of the
    # resonance, as a fraction of the loop diameter
    near = np.abs(ff - t['fr']) < 2 * lw
    if near.any():
        zb = sweep_model(ff[near], cal, corrected = False)
        diam = 2 * derived(t)['radius'] * abs(target_params(cal, ft)['g0'])
        miss = float(np.max(np.abs(zr[near] - zb)) / max(diam, 1e-30))
    else:
        miss = np.nan
    flags['pole_misfit'] = (miss, not (miss < POLE_MISFIT_MAX))
    # largest move of the curve by the lineshape correction within 2
    # linewidths of the resonance, as a fraction of the loop diameter
    if _has_corr(cal):
        u = (ff - cal['ft']) / lw
        near = np.abs(ff - t['fr']) < 2 * lw
        mz = sweep_model(ff[near], cal, corrected = False)
        diam = 2 * derived(t)['radius'] * abs(target_params(cal, ft)['g0'])
        qmax = float(np.max(np.abs(mz * correction(cal['corr'], u[near])))
                     / diam) if near.any() else np.nan
    else:
        qmax = np.nan
    flags['lineshape'] = (qmax, bool(qmax > LINESHAPE_MAX))
    flags['fr_in_sweep'] = (t['fr'], not (ff[0] < t['fr'] < ff[-1]))
    flags['span_linewidths'] = (span / lw, span / lw < 2)
    # past bifurcation usually means the tone power was set wrong: rejected
    # by default; the noise is not trustworthy even if x can be recovered
    flags['bifurcated'] = (t['a'], t['a'] > BIFURCATION_A)
    flags['a_near_bif'] = (t['a'],
                           0.9 * BIFURCATION_A < t['a'] <= BIFURCATION_A)
    flags['phi'] = (t['phi'], abs(t['phi']) > 1.2)
    flags['tone_linewidths'] = ((ft - t['fr']) / lw, abs(ft - t['fr'])
                                > 2 * lw)
    xs = sweep_inversion(ff, zr, cal)
    near = np.abs(1 - ff / ft) * t['Qr'] < 2
    med = float(np.median(np.abs(xs.real[near])) * t['Qr']) \
        if near.sum() > 5 else np.nan
    flags['sweep_inv_err'] = (med, not (med < 0.03))
    return flags


################################################################################
############################### Pipeline storage ###############################
################################################################################
def to_table(cal):
    """
    Fixed-size arrays of a calibration, for per-row pipeline storage.

    Parameters:
    cal (dict): ``calibrate`` output.

    Returns:
    res (np.array): (NMAX, len(RES_COLS)), unused rows NaN.
    bg (np.array): (len(BG_COLS),).
    target (int): target row of ``res``.
    status (int): index in STATUS.
    flags (int): bit k set if FLAG_NAMES[k] is bad.
    info (np.array): (len(INFO_COLS),).
    radius (float): model circle radius of the target (normalised frame).
    corr (np.array): (NQ, len(CORR_COLS)) lineshape correction table, NaN
        if none.
    """
    res = np.full((NMAX, len(RES_COLS)), np.nan)
    for k, r in enumerate(cal['res'][:NMAX]):
        res[k] = [r['fr'], r['Qr'], r['amp'], r['phi'], r['a'],
                  r.get('tone', np.nan), r.get('tone_ts', np.nan),
                  r.get('kind', 0)]
    b = cal['bg']
    bg = np.array([b['g0'].real, b['g0'].imag, b['tau'], b['g1'],
                   cal['f_ref'], cal['ft_sweep']])
    bits = 0
    for k, name in enumerate(FLAG_NAMES):
        if cal['flags'].get(name, (0, False))[1]:
            bits |= 1 << k
    t = cal['res'][cal['target']]
    chi = list(cal['chi2'].values())
    info = np.array([cal['n_listed'], cal['n_extra'],
                     cal['flags']['nrmse'][0],
                     cal['flags']['sweep_inv_err'][0], chi[0], chi[-1],
                     cal['sigma'], cal['flags']['tone_linewidths'][0],
                     t['a'], cal['decision'],
                     cal['flags'].get('lineshape', (np.nan,))[0]],
                    dtype = float)
    radius = derived(t)['radius']
    corr = np.asarray(cal['corr'], float) if _has_corr(cal) else \
        np.full((NQ, len(CORR_COLS)), np.nan)
    return (res, bg, int(cal['target']), STATUS.index(cal['status']), bits,
            info, float(radius), corr)


def from_table(res, bg, target, ft, corr = None):
    """
    Calibration dict (enough for ``apply``, ``sweep_model`` and
    ``sweep_inversion``) from the stored arrays.

    Parameters:
    res, bg, target: see ``to_table``.
    ft (float): the tone.
    corr (np.array or None): the lineshape correction table (``to_table``);
        None or NaN: no correction (stores made before it existed).

    Returns:
    cal (dict): bg, res, target, f_ref, ft, ft_sweep, corr.
    """
    res = np.asarray(res, float)
    bg = np.asarray(bg, float)
    rows = [dict(zip(RES_COLS, r)) for r in res if np.isfinite(r[0])]
    for r in rows:
        r['kind'] = int(r['kind'])
    return dict(bg = dict(g0 = complex(bg[0], bg[1]), tau = bg[2], g1 = bg[3]),
                res = rows, target = int(target), f_ref = float(bg[4]),
                ft = float(ft), ft_sweep = float(bg[5]),
                corr = None if corr is None or not np.all(np.isfinite(
                    np.asarray(corr, float))) else np.asarray(corr, float))


def flag_names(bits):
    """
    Names of the bad flags in a flag bit field.
    """
    return [name for k, name in enumerate(FLAG_NAMES) if int(bits) >> k & 1]


def _nan_table():
    """Outputs of fit_pole_step for a row with no calibration."""
    return (np.full((NMAX, len(RES_COLS)), np.nan),
            np.full(len(BG_COLS), np.nan), -1, STATUS.index('rejected'), 0,
            np.full(len(INFO_COLS), np.nan), np.nan,
            np.full((NQ, len(CORR_COLS)), np.nan))


def fit_range_param(lo, hi):
    """
    The fit range of the ``pole_fit_lo`` and ``pole_fit_hi`` parameters.

    Parameters:
    lo, hi (float or None): Hz; 0, None or NaN: not set.

    Returns:
    fit_range (tuple or None): (lo, hi), or None if either is not set.
    """
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(lo) and np.isfinite(hi) and lo > 0 and hi > 0
            and lo != hi):
        return None
    return (min(lo, hi), max(lo, hi))


def fit_pole_step(ff, zf_rmv, ft, fres, fres_all, pole_tones, pole_tones_ts,
                  pole_decision, pole_max_extra, pole_fit_span_lw = 0.,
                  pole_fit_lo = 0., pole_fit_hi = 0., pole_correct = 1):
    """
    Pipeline step ``fit_pole``: ``calibrate`` one row, as fixed-size arrays
    (``to_table``).

    Parameters:
    ff, zf_rmv: fine sweep and gain-removed fine sweep.
    ft (float): timestream tone.
    fres (float): the row's sweep tone.
    fres_all (np.array): every listed resonance.
    pole_tones, pole_tones_ts (np.array): every row's sweep and timestream
        tones (``get_pole_tones``); empty: no tone information (driven
        neighbors are then not recognized).
    pole_decision (int or str): see ``decision_code``.
    pole_max_extra (int): most unlisted resonances searched for.
    pole_fit_span_lw (float or None): the fit window, linewidths of the
        tone (``calibrate``'s ``fit_span_lw``). 0 or None (default): the
        whole sweep.
    pole_fit_lo, pole_fit_hi (float): a fit range drawn by hand, Hz
        (``calibrate``'s ``fit_range``), used in place of the window when
        both are set (> 0). Default 0: none.
    pole_correct (int or bool): fit the lineshape correction (default 1);
        0: the pole model alone.

    Returns:
    pole_res, pole_bg, pole_target, pole_status, pole_flags, pole_info,
    circ_radius, pole_corr: see ``to_table``.
    """
    if np.isfinite(np.asarray(zf_rmv, complex)).sum() < 10:
        # e.g. the gain fit failed: nothing to fit
        table = list(_nan_table())
        table[4] = 1 << FLAG_NAMES.index('fit_failed')
        return tuple(table)
    tones = np.asarray(pole_tones, float).ravel()
    tones_ts = np.asarray(pole_tones_ts, float).ravel()
    if not len(tones):
        tones = tones_ts = None
    elif len(tones_ts) != len(tones):
        tones_ts = None
    cal = calibrate(np.asarray(ff, float), np.asarray(zf_rmv, complex),
                    float(ft), fres_all, ft_sweep = float(fres),
                    tones = tones, tones_ts = tones_ts,
                    decision = pole_decision,
                    max_extra = int(pole_max_extra),
                    fit_span_lw = None if pole_fit_span_lw is None
                    else float(pole_fit_span_lw),
                    fit_range = fit_range_param(pole_fit_lo, pole_fit_hi),
                    correct = correct_param(pole_correct))
    return to_table(cal)


def correct_param(value):
    """
    The ``pole_correct`` parameter as a bool (unset or NaN: on).

    Parameters:
    value (int, bool, float or None): the stored parameter.

    Returns:
    correct (bool): fit the lineshape correction.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return True
    return True if not np.isfinite(v) else bool(v)


def tone_theta_offset(cal, ft):
    """
    Rotation that puts the model's own point at the tone (the noiseless
    steady state, nonlinearity included) at theta = 0, about the model
    circle centre. No timestream needed; theta then reads the excursion
    from the sweep's operating point (a drift between sweep and stream
    shows as a theta offset, not in x).

    Parameters:
    cal (dict): ``calibrate`` output (or ``from_table``).
    ft (float): tone frequency, Hz.

    Returns:
    theta_offset (float): rad.
    """
    p = target_params(cal, float(ft))
    R0 = res_factor(np.array([float(ft)]), p['fr'], p['Qr'], p['amp'],
                    p['phi'], p['a'])[0]
    return float(np.angle(R0 - derived(p)['center']))


def pole_theta_offset(ft, pole_res, pole_bg, pole_target):
    """
    Pipeline step ``get_pole_theta_offset``: ``tone_theta_offset`` of the
    row (kept per row, so every chunk of a long stream shares it).

    Returns:
    theta_phase_offset (float): rad (NaN for a row without calibration).
    """
    if int(pole_target) < 0:
        return np.nan
    cal = from_table(pole_res, pole_bg, pole_target, float(ft))
    return tone_theta_offset(cal, ft)


def pole_invert(ft, zt_rmv, pole_res, pole_bg, pole_target, pole_status,
                theta_phase_offset, pole_corr = None):
    """
    Calibration step ``pole_invert_t``: every calibrated quantity of a
    timestream (vectorized over rows: arrays with one entry per row along
    axis 0). Rejected rows give NaN.

    Parameters:
    ft (np.array): tones, (nrows,).
    zt_rmv (np.array, complex): timestreams, (nrows, nsamples).
    pole_res, pole_bg, pole_target, pole_status: ``fit_pole`` outputs.
    theta_phase_offset (np.array): ``get_pole_theta_offset`` output.
    pole_corr (np.array or None): ``fit_pole``'s lineshape correction tables,
        (nrows, NQ, 3); None: no correction.

    Returns:
    xt (full inversion), xt_hybrid, xit (dissipation), At, thetat: arrays
        (nrows, nsamples).
    """
    ft = np.atleast_1d(np.asarray(ft, float))
    zt = np.atleast_2d(np.asarray(zt_rmv, complex))
    pole_res = np.asarray(pole_res, float).reshape(len(ft), NMAX, -1)
    pole_bg = np.asarray(pole_bg, float).reshape(len(ft), -1)
    target = np.atleast_1d(pole_target)
    status = np.atleast_1d(pole_status)
    off = np.atleast_1d(np.asarray(theta_phase_offset, float))
    corr = None if pole_corr is None else \
        np.asarray(pole_corr, float).reshape(len(ft), NQ, -1)
    outs = [np.full(zt.shape, np.nan) for _ in range(5)]
    for i in range(len(ft)):
        if int(target[i]) < 0 or int(status[i]) == STATUS.index('rejected'):
            continue
        cal = from_table(pole_res[i], pole_bg[i], target[i], ft[i],
                         None if corr is None else corr[i])
        o = apply(cal, zt[i], ft[i], theta_offset = float(off[i]))
        for k, key in enumerate(('x_bare', 'x', 'xi', 'A', 'theta')):
            outs[k][i] = o[key]
    return tuple(outs)


def pole_invert_row(ft, zt_rmv, pole_res, pole_bg, pole_target, pole_status,
                    theta_phase_offset, pole_corr = None):
    """
    Calibration step ``pole_invert_t`` for one row (cal steps are per-row):
    ``pole_invert`` with one row's inputs.

    Parameters:
    ft (float): tone.
    zt_rmv (np.array, complex): timestream, (nsamples,).
    pole_res, pole_bg, pole_target, pole_status, theta_phase_offset,
        pole_corr: the row's ``fit_pole`` and ``get_pole_theta_offset``
        outputs (pole_corr None: no correction).

    Returns:
    xt (full inversion), xt_hybrid, xit, At, thetat (np.array):
        (nsamples,) each.
    """
    outs = pole_invert(ft, np.asarray(zt_rmv)[None], np.asarray(pole_res)[None],
                       np.asarray(pole_bg)[None], pole_target, pole_status,
                       theta_phase_offset,
                       None if pole_corr is None else
                       np.asarray(pole_corr)[None])
    return tuple(o[0] for o in outs)


def pole_invert_f(ff, zf_rmv, pole_res, pole_bg, pole_target, ft,
                  pole_corr = None):
    """
    Calibration step ``pole_invert_f``: the sweep's self-inversion (each
    point inverted at its own frequency; ideally 0) and the fitted model,
    for checks and plots.

    Returns:
    xf_pole (np.array, complex): complex x of each sweep point.
    zf_pole (np.array, complex): the N-pole model at ff (gain-removed),
        with the lineshape correction (pole_corr; None: without).
    """
    ff = np.asarray(ff, float)
    if int(pole_target) < 0:
        return (np.full(len(ff), np.nan + 0j), np.full(len(ff), np.nan + 0j))
    cal = from_table(pole_res, pole_bg, pole_target, float(ft), pole_corr)
    return sweep_inversion(ff, zf_rmv, cal), sweep_model(ff, cal)


def tones_step(pole_tones_given, pole_tones_ts_given):
    """
    Analysis step ``get_pole_tones``: every row's sweep and timestream tones
    (filled in by 5b_calibrate_streams_pole.py from the DataSet's ``fres``
    and ``ft``). A scalar (the template's ``false``), None or an empty list
    means no tone information.

    Returns:
    pole_tones, pole_tones_ts (np.array): float arrays (empty: none).
    """
    def tones(value):
        """Float array of a tone list (empty for a scalar or None)."""
        if value is None or np.ndim(value) == 0:
            return np.zeros(0)
        return np.asarray(value, float).ravel()

    t, ts = tones(pole_tones_given), tones(pole_tones_ts_given)
    if len(ts) != len(t):
        ts = t.copy()
    return t, ts
