"""
Tests for the pole-inversion review panel (citkid.pipeline.interactive.pole).
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from citkid.pipeline.framework import plStep
from citkid.pipeline.interactive.core import get_panel_class
from citkid.pipeline.interactive.pole import (
    PoleFitPanel, review_order, summary_text)
from citkid.xcal import poleinv


def _row(fr = 400e6, Qr = 2e4, amp = 0.6, n = 200, seed = 0):
    """One fitted single-resonator row: sweep, timestream and fit table."""
    rng = np.random.default_rng(seed)
    lw = fr / Qr
    ff = np.linspace(fr - 4 * lw, fr + 4 * lw, n)
    bg = dict(g0 = 1 + 0j, tau = 0., g1 = 0.)
    res = [dict(fr = fr, Qr = Qr, amp = amp, phi = 0.1, a = 0.2)]
    zf = poleinv.model(ff, bg, res, fr)
    zf = zf + 1e-3 * (rng.normal(size = n) + 1j * rng.normal(size = n))
    zt = poleinv.model(np.full(500, fr), bg, res, fr)
    zt = zt + 2e-3 * (rng.normal(size = 500) + 1j * rng.normal(size = 500))
    table = poleinv.fit_pole_step(ff, zf, fr, fr, np.array([fr]),
                                  np.array([]), np.array([]), 0, 2)
    return ff, zf, zt, table


def _panel(qt_app, rows, decision = None):
    """A PoleFitPanel over a fake DataSet built from ``_row`` outputs."""
    names = ('pole_res', 'pole_bg', 'pole_target', 'pole_status',
             'pole_flags', 'pole_info', 'circ_radius', 'pole_corr')
    DS = SimpleNamespace(
        nrows = len(rows), ff = [r[0] for r in rows],
        zf_rmv = [r[1] for r in rows], zt_rmv = [r[2] for r in rows],
        ft = [float(r[0][len(r[0]) // 2]) for r in rows])
    for k, name in enumerate(names):
        setattr(DS, name, [r[3][k] for r in rows])
    if decision is not None:
        DS.pole_decision = decision
    AR = MagicMock()
    AR.DS = DS
    AR.analysis_steps = [
        plStep('fit_pole', lambda: None, ['ff'], list(names), 'per-row'),
        plStep('get_pole_theta_offset', lambda: None, ['ft'],
               ['theta_phase_offset'], 'per-row')]
    AR._get_yaml_params.return_value = {'pole_decision': 0,
                                        'pole_max_extra': 2}
    return PoleFitPanel(AR, ('fit_pole', 'get_pole_theta_offset'),
                        data_idx = 0)


def test_panel_is_registered():
    assert get_panel_class(('fit_pole', 'get_pole_theta_offset')) \
        is PoleFitPanel


def test_panel_plots_and_status(qt_app):
    row = _row()
    panel = _panel(qt_app, [row])
    panel.update_plots()
    x, y = panel._amp_model.getData()
    assert len(x) == len(row[0]) and np.all(np.isfinite(y))
    _, resid = panel._res_curve.getData()
    assert np.median(resid) < 5
    assert panel._status_label.text().startswith('ok')
    # the tone plus one marker for the target
    assert len(panel._lines) == 2
    panel.clear_plots()
    assert panel._lines == []


def test_panel_params_follow_the_decision_box(qt_app):
    panel = _panel(qt_app, [_row(), _row(seed = 1)], decision = [2, None])
    fit = panel.steps[0]
    assert panel.get_params_for_step(fit) == dict(pole_decision = 2,
                                                  pole_max_extra = 2)
    assert panel.get_params_for_step(panel.steps[1]) == {}
    panel._decision.setCurrentIndex(6)  # reject
    panel._extra_spin.setValue(0)
    assert panel.get_params_for_step(fit) == dict(pole_decision = -1,
                                                  pole_max_extra = 0)
    # the second row has no stored decision: the YAML default
    panel.data_idx = 1
    panel.on_data_idx_changing()
    assert panel.decision() == 0


def test_nan_outputs_mark_rejected(qt_app):
    panel = _panel(qt_app, [_row()])
    out = panel._nan_outputs()
    assert out['pole_target'] == -1
    assert poleinv.STATUS[out['pole_status']] == 'rejected'
    assert out['pole_res'].shape == (poleinv.NMAX, len(poleinv.RES_COLS))
    assert np.isnan(out['theta_phase_offset'])


def test_bad_row_plots_without_model(qt_app):
    row = _row()
    table = poleinv._nan_table()
    panel = _panel(qt_app, [(row[0], row[1], row[2], table)])
    panel.update_plots()
    assert len(panel._amp_model.getData()[0] or []) == 0
    assert 'bad' in panel._status_label.text()


def test_summary_text_names_flags():
    res, bg, target, status, flags, info, radius, corr = _row()[3]
    text = summary_text(res, info, poleinv.STATUS.index('flagged'),
                        1 << poleinv.FLAG_NAMES.index('driven_neighbor'),
                        400e6)
    assert text.startswith('flagged: driven_neighbor')
    assert '1 resonance (target + 0 listed + 0 unlisted)' in text
    assert 'lineshape 0.0' in text


def test_theta_zero_is_the_model_point_at_the_tone():
    """The θ offset comes from the model at the tone: no timestream."""
    for ft_lw in (0., 0.4):
        fr, Qr = 400e6, 2e4
        ft = fr + ft_lw * fr / Qr
        ff, zf, _, table = _row()
        res, bg, target = table[:3]
        off = poleinv.pole_theta_offset(ft, res, bg, target)
        cal = poleinv.from_table(res, bg, target, ft)
        p = poleinv.target_params(cal, ft)
        z0 = p['g0'] * poleinv.res_factor(np.array([ft]), p['fr'], p['Qr'],
                                          p['amp'], p['phi'], p['a'])
        theta = poleinv.apply(cal, z0, ft, theta_offset = off)['theta']
        assert abs(theta[0]) < 1e-9


def test_review_order_puts_flagged_rows_first():
    class _DS:
        pole_status = [0, 1, 0, 2, 0]

        def saved_row_mask(self, name):
            return np.array([True, True, True, True, False])
    rows, n_first = review_order(_DS())
    assert rows == [1, 3, 4, 0, 2]
    assert n_first == 3


def test_lineshape_correction_is_small_for_a_model_sweep():
    """A sweep the model describes: the correction stays at the noise."""
    table = _row()[3]
    info = dict(zip(poleinv.INFO_COLS, table[5]))
    assert table[7].shape == (poleinv.NQ, len(poleinv.CORR_COLS))
    assert np.all(np.isfinite(table[7]))
    assert info['lineshape'] < 0.01
    assert poleinv.STATUS[table[3]] == 'ok'


def test_lineshape_correction_follows_a_distorted_sweep():
    """Compressing readout: the corrected curve follows the sweep, and the
    sweep self-inversion improves; the correction size is flagged."""
    fr, Qr, n = 400e6, 2e4, 400
    lw = fr / Qr
    rng = np.random.default_rng(3)
    ff = np.linspace(fr - 3 * lw, fr + 3 * lw, n)
    bg = dict(g0 = 1 + 0j, tau = 0., g1 = 0.)
    res = [dict(fr = fr, Qr = Qr, amp = 0.7, phi = 0.1, a = 0.1)]
    z = poleinv.model(ff, bg, res, fr)
    z = z * (1 - 0.15 * np.abs(z) ** 2) * np.exp(0.15j * np.abs(z) ** 2)
    z = z + 3e-4 * (rng.normal(size = n) + 1j * rng.normal(size = n))
    cal = poleinv.calibrate(ff, z, fr)
    plain = poleinv.calibrate(ff, z, fr, correct = False)
    near = np.abs(ff - fr) < 2 * lw
    err = lambda c: np.median(np.abs(
        poleinv.sweep_inversion(ff, z, c).real[near])) * Qr
    assert err(cal) < 0.5 * err(plain)
    resid = np.abs(z - poleinv.sweep_model(ff, cal))
    assert np.median(resid) < 2 * 3e-4 * np.sqrt(2)
    assert cal['flags']['lineshape'][0] > 0
    assert not plain['flags']['lineshape'][1]


def test_failed_fit_does_not_pull_in_distant_neighbors():
    """A sweep with no resonance in it (the single fit runs to a tiny Qr)
    and a dense resonance list: only resonances near the window are
    fitted, at most MAX_LISTED, and the fit finishes."""
    import time
    rng = np.random.default_rng(5)
    f0 = 600e6
    ff = np.linspace(f0 - 60e3, f0 + 60e3, 300)
    z = (1 + 0.01 * (ff - f0) / 60e3) * np.exp(0.2j)
    z = z + 3e-3 * (rng.normal(size = 300) + 1j * rng.normal(size = 300))
    fres_all = np.concatenate([[f0], f0 + np.arange(1, 41) * 2e6,
                               [f0 + 50e3, f0 - 70e3, f0 + 80e3,
                                f0 - 90e3, f0 + 100e3]])
    t0 = time.time()
    cal = poleinv.calibrate(ff, z, f0, fres_all)
    assert time.time() - t0 < 60
    far = [r for r in cal['res'] if abs(r['fr'] - f0) > 1e6]
    assert len(cal['res']) <= 1 + poleinv.MAX_LISTED
    assert not far or all(r['kind'] != 1 or abs(r['fr'] - f0) < 1e6
                          for r in far)


def test_fit_span_mask_keeps_the_whole_sweep_for_the_correction():
    """fit_span_lw fits the model near the resonance only; the result
    still inverts the sweep well, and the correction spans the sweep."""
    fr, Qr, n = 400e6, 2e4, 600
    lw = fr / Qr
    rng = np.random.default_rng(4)
    ff = np.linspace(fr - 10 * lw, fr + 10 * lw, n)
    bg = dict(g0 = 1 + 0j, tau = 0., g1 = 0.)
    res = [dict(fr = fr, Qr = Qr, amp = 0.6, phi = 0.1, a = 0.2)]
    z = poleinv.model(ff, bg, res, fr)
    z = z + 1e-3 * (rng.normal(size = n) + 1j * rng.normal(size = n))
    cal = poleinv.calibrate(ff, z, fr, fit_span_lw = 2.)
    assert any('fit_span_lw' in s for s in cal['notes'])
    t = cal['res'][cal['target']]
    assert abs(t['fr'] - fr) < 0.02 * lw
    assert abs(t['Qr'] / Qr - 1) < 0.03
    near = np.abs(ff - fr) < 2 * lw
    err = np.median(np.abs(poleinv.sweep_inversion(ff, z, cal).real[near]))
    assert err * Qr < 0.03
    u = cal['corr'][:, 0]
    assert u.min() < -9 and u.max() > 9


def test_inversion_without_a_correction_table():
    """Stores fitted before the correction (no pole_corr, or NaN) invert
    with the model alone."""
    ff, zf, zt, table = _row()
    res, bg, target, status = table[:4]
    off = poleinv.pole_theta_offset(float(ff[100]), res, bg, target)
    a = poleinv.pole_invert_row(float(ff[100]), zt, res, bg, target, status,
                                off)
    b = poleinv.pole_invert_row(float(ff[100]), zt, res, bg, target, status,
                                off, np.full((poleinv.NQ, 3), np.nan))
    c = poleinv.pole_invert_row(float(ff[100]), zt, res, bg, target, status,
                                off, table[7])
    assert np.allclose(a[1], b[1])
    # the correction of a model sweep is at the noise level
    assert np.median(np.abs(a[1] - c[1])) * 2e4 < 0.01
