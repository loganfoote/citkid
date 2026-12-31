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


def test_panel_params_follow_the_resonance_count(qt_app):
    """One box: the exact number of resonances. It starts at a count
    chosen before, else at what the automatic fit used."""
    panel = _panel(qt_app, [_row(), _row(seed = 1)], decision = [2, None])
    fit = panel.steps[0]
    assert panel.get_params_for_step(fit) == dict(
        pole_decision = 2, pole_max_extra = 0, pole_fit_span_lw = 0.,
        pole_fit_lo = 0., pole_fit_hi = 0., pole_correct = 1)
    assert panel.get_params_for_step(panel.steps[1]) == {}
    assert panel._count_spin.minimum() == 1
    assert panel._count_spin.maximum() == poleinv.NMAX
    assert not hasattr(panel, '_span_spin')   # only the drawn range
    panel._count_spin.setValue(1)
    panel._correct_box.setChecked(False)
    panel._set_drawn((1., 2.))
    assert panel.get_params_for_step(fit) == dict(
        pole_decision = 1, pole_max_extra = 0, pole_fit_span_lw = 0.,
        pole_fit_lo = 1., pole_fit_hi = 2., pole_correct = 0)
    panel._clear_drawn()
    assert panel._range_label.text().startswith('fit range: whole sweep')
    assert panel.get_params_for_step(fit)['pole_fit_lo'] == 0.
    # the choices of a run row come back when the row is shown again
    panel.run_steps()
    panel._correct_box.setChecked(True)
    panel.on_data_idx_changing()
    assert not panel._correct_box.isChecked()
    # the second row has no count chosen (auto): it starts at the number
    # of resonances the automatic fit used
    panel.data_idx = 1
    panel.on_data_idx_changing()
    res = np.asarray(panel.AR.DS.pole_res[1], float)
    assert panel.decision() == max(1, int(np.isfinite(res[:, 0]).sum()))


def test_count_is_exact_with_listed_neighbors():
    """A count of two with three listed neighbors near the tone fits two
    resonances (the target and the closest listed neighbor as the
    start), not four."""
    fr, Qr, n = 400e6, 2e4, 800
    lw = fr / Qr
    rng = np.random.default_rng(3)
    ff = np.linspace(fr - 12 * lw, fr + 12 * lw, n)
    bg = dict(g0 = 1 + 0j, tau = 0., g1 = 0.)
    fs = [fr, fr + 4 * lw, fr - 6 * lw, fr + 9 * lw]
    res = [dict(fr = f, Qr = Qr, amp = 0.5, phi = 0., a = 0.) for f in fs]
    z = poleinv.model(ff, bg, res, fr)
    z = z + 1e-3 * (rng.normal(size = n) + 1j * rng.normal(size = n))
    cal = poleinv.calibrate(ff, z, fr, fres_all = fs, decision = 2)
    assert len(cal['res']) == 2
    note = [s for s in cal['notes'] if 'listed neighbor' in s][0]
    assert f'{fr + 4 * lw:.1f}' in note and f'{fr - 6 * lw:.1f}' not in note
    assert cal['flags']['multi_resonance'] == (2, True)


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


def test_bifurcated_only_rows_and_marked_rows_in_review():
    """Rows flagged only bifurcated are picked (not with another flag,
    not ok, not already marked bad); rows marked bad are not reviewed
    again with 'flagged' and come last."""
    from citkid.pipeline.interactive.pole import bifurcated_only_rows
    bif = 1 << poleinv.FLAG_NAMES.index('bifurcated')
    nrm = 1 << poleinv.FLAG_NAMES.index('nrmse')

    class _DS:
        pole_status = [1, 1, 0, 2, 1, 1]
        pole_flags = [bif, bif | nrm, 0, 0, bif, nrm]
        pole_target = [0, 0, 0, -1, 0, 0]

        def saved_row_mask(self, name):
            return np.array([True, True, True, True, False, True])
    assert bifurcated_only_rows(_DS()) == [0]
    rows, n_first = review_order(_DS())
    assert rows == [0, 1, 4, 5, 2, 3] and n_first == 4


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
    assert time.time() - t0 < 120
    far = [r for r in cal['res'] if abs(r['fr'] - f0) > 1e6]
    assert len(cal['res']) <= 1 + poleinv.MAX_LISTED
    assert not far or all(r['kind'] != 1 or abs(r['fr'] - f0) < 1e6
                          for r in far)


def test_fit_window_covers_the_model_and_the_correction():
    """fit_span_lw fits the model and the correction near the resonance
    only (the correction table spans the window, fit_window gives it);
    the result still inverts the sweep well."""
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
    assert -2.5 < u.min() < -1.5 and 1.5 < u.max() < 2.5
    table = poleinv.to_table(cal)
    lo, hi = poleinv.fit_window(table[7], fr, table[0], table[2])
    assert abs(lo - (fr - 2 * lw)) < 0.2 * lw
    assert abs(hi - (fr + 2 * lw)) < 0.2 * lw
    # no window: the whole sweep
    whole = poleinv.calibrate(ff, z, fr)
    t = poleinv.to_table(whole)
    lo, hi = poleinv.fit_window(t[7], fr, t[0], t[2])
    assert abs(lo - ff[0]) < 0.2 * lw and abs(hi - ff[-1]) < 0.2 * lw
    assert poleinv.fit_window(None, fr, t[0], t[2])[0] != \
        poleinv.fit_window(None, fr, t[0], t[2])[0]  # NaN


def _double(seed = 6):
    """A single-tone sweep with an unlisted neighbor 6 linewidths up."""
    fr, Qr, n = 400e6, 2e4, 800
    lw = fr / Qr
    rng = np.random.default_rng(seed)
    ff = np.linspace(fr - 10 * lw, fr + 10 * lw, n)
    bg = dict(g0 = 1 + 0j, tau = 0., g1 = 0.)
    res = [dict(fr = fr, Qr = Qr, amp = 0.6, phi = 0.1, a = 0.),
           dict(fr = fr + 6 * lw, Qr = Qr, amp = 0.6, phi = 0., a = 0.)]
    z = poleinv.model(ff, bg, res, fr)
    z = z + 1e-3 * (rng.normal(size = n) + 1j * rng.normal(size = n))
    return ff, z, fr, lw


def test_fit_window_keeps_a_neighbor_out_of_the_correction():
    """Fitted as a single over the whole sweep, the lineshape correction
    copies the neighbor's dip into the calibration curve; with a window
    that leaves the neighbor out, the curve there is the target's model
    alone, and the target's fit is closer to the truth."""
    ff, z, fr, lw = _double()
    near_nb = np.abs(ff - (fr + 6 * lw)) < 0.3 * lw
    whole = poleinv.calibrate(ff, z, fr, decision = 'single')
    win = poleinv.calibrate(ff, z, fr, decision = 'single', fit_span_lw = 3.)
    dip = lambda c: np.min(np.abs(poleinv.sweep_model(ff[near_nb], c)))
    assert dip(whole) < 0.6       # the correction made a second dip
    assert dip(win) > 0.9         # flat: the correction stops at the window
    t_w, t_s = whole['res'][whole['target']], win['res'][win['target']]
    assert abs(t_s['fr'] - fr) <= abs(t_w['fr'] - fr) + 0.01 * lw
    assert abs(t_s['Qr'] / 2e4 - 1) < 0.05


def test_more_than_one_resonance_is_flagged():
    """A model with two resonances is flagged; one with one is not
    flagged for it."""
    ff, z, fr, lw = _double()
    two = poleinv.calibrate(ff, z, fr, decision = 'two')
    one = poleinv.calibrate(ff, z, fr, decision = 'single',
                            fit_span_lw = 3.)
    assert two['flags']['multi_resonance'] == (2, True)
    assert two['status'] == 'flagged'
    assert one['flags']['multi_resonance'] == (1, False)
    bits = poleinv.to_table(two)[4]
    assert 'multi_resonance' in poleinv.flag_names(int(bits))


def test_correction_switch():
    """pole_correct 0 fits the pole model alone (a correction table of
    zeros, which keeps the fit range); unset or NaN means on. A drawn
    range is kept with the correction off, and the panel shades it (not
    the whole sweep)."""
    ff, z, fr, lw = _double()
    args = (ff, z, fr, fr, np.array([fr]), np.array([]), np.array([]),
            1, 0, 3.)
    on = poleinv.fit_pole_step(*args)
    off = poleinv.fit_pole_step(*args, pole_correct = 0)
    assert np.any(on[7][:, 1:] != 0)
    assert np.isfinite(off[7]).all() and np.all(off[7][:, 1:] == 0)
    assert poleinv.fit_window(on[7], fr, on[0], on[2]) == \
        poleinv.fit_window(off[7], fr, off[0], off[2])
    drawn = (fr - 8 * lw, fr + 3 * lw)
    off_d = poleinv.fit_pole_step(*args[:-1], 0., *drawn, pole_correct = 0)
    lo, hi = poleinv.fit_window(off_d[7], fr, off_d[0], off_d[2])
    step = ff[1] - ff[0]
    assert abs(lo - drawn[0]) < 2 * step and abs(hi - drawn[1]) < 2 * step
    assert poleinv.correct_param(None) and poleinv.correct_param(np.nan)
    assert not poleinv.correct_param(0) and poleinv.correct_param(1)


def test_bad_pole_only_fit_is_flagged():
    """The pole model alone is checked near the resonance even with a
    lineshape correction: a good fit passes, a model that misses the
    sweep (here Qr doubled) is flagged pole_misfit."""
    import copy
    ff, z, fr, lw = _double()
    cal = poleinv.calibrate(ff, z, fr, decision = 'single',
                            fit_span_lw = 3.)
    assert not cal['flags']['pole_misfit'][1]
    bad = copy.deepcopy(cal)
    bad['res'][bad['target']]['Qr'] *= 2
    info = dict(success = True, resid = z - poleinv.sweep_model(
        ff, bad, corrected = False))
    flags = poleinv.sweep_flags(ff, z, fr, bad, info)
    assert flags['pole_misfit'][1]
    assert flags['nrmse'][1] or flags['pole_misfit'][0] > 0.1


def test_drawn_fit_range_replaces_the_window():
    """A fit range given by hand (here one that leaves the neighbor out on
    one side only, not centred on the tone) is the one fitted; too few
    points in it, or unset parameters, fall back."""
    ff, z, fr, lw = _double()
    rng_ = (fr - 8 * lw, fr + 3 * lw)
    cal = poleinv.calibrate(ff, z, fr, decision = 'single', fit_range = rng_,
                            fit_span_lw = 1.)
    assert any('fit range given' in s for s in cal['notes'])
    t = poleinv.to_table(cal)
    lo, hi = poleinv.fit_window(t[7], fr, t[0], t[2])
    step = ff[1] - ff[0]
    assert abs(lo - rng_[0]) < 2 * step and abs(hi - rng_[1]) < 2 * step
    near_nb = np.abs(ff - (fr + 6 * lw)) < 0.3 * lw
    assert np.min(np.abs(poleinv.sweep_model(ff[near_nb], cal))) > 0.9
    tiny = poleinv.calibrate(ff, z, fr, fit_range = (fr, fr + 0.1 * lw))
    assert any('not used' in s for s in tiny['notes'])
    assert poleinv.fit_range_param(0, 0) is None
    assert poleinv.fit_range_param(5., np.nan) is None
    assert poleinv.fit_range_param(2e8, 1e8) == (1e8, 2e8)
    # through the pipeline step
    table = poleinv.fit_pole_step(ff, z, fr, fr, np.array([fr]),
                                  np.array([]), np.array([]), 1, 0, 0.,
                                  *rng_)
    lo2, hi2 = poleinv.fit_window(table[7], fr, table[0], table[2])
    assert abs(lo2 - lo) < 1 and abs(hi2 - hi) < 1


def test_panel_drag_sets_the_fit_range(qt_app):
    """Shift + drag in the sweep plot (the IQ fit panel's mask view box)
    sets the row's fit range (Hz) for the next Run; Reset Mask goes back
    to the window. Points outside the fitted range are plotted grey."""
    from citkid.pipeline.interactive.fit_iq import _MaskViewBox
    ff, z, fr, lw = _double()
    table = poleinv.fit_pole_step(ff, z, fr, fr, np.array([fr]),
                                  np.array([]), np.array([]), 1, 0, 3.)
    zt = np.full(50, z[len(z) // 2])
    panel = _panel(qt_app, [(ff, z, zt, table)])
    panel.update_plots()
    n_in = len(panel._amp_data.getData()[0])
    n_out = len(panel._amp_excl.getData()[0])
    assert n_in + n_out == len(ff) and 0 < n_in < len(ff)
    f0 = panel._f0
    vb = panel._plot_amp.getViewBox()
    assert isinstance(vb, _MaskViewBox)
    assert not panel._window.movable
    vb.sig_range_selected.emit((fr - 8 * lw - f0) * 1e-3,
                               (fr + 3 * lw - f0) * 1e-3)
    lo, hi = panel._window.getRegion()
    assert abs(lo - (fr - 8 * lw - f0) * 1e-3) < 1e-6
    p = panel.get_params_for_step(panel.steps[0])
    assert abs(p['pole_fit_lo'] - (fr - 8 * lw)) < 1
    assert abs(p['pole_fit_hi'] - (fr + 3 * lw)) < 1
    assert 'drawn' in panel._range_label.text()
    assert 'Run' in panel._range_label.text()
    panel._clear_drawn()
    p = panel.get_params_for_step(panel.steps[0])
    assert p['pole_fit_lo'] == p['pole_fit_hi'] == 0.
    # a range stored for the row comes back when the row is shown
    panel.AR._get_yaml_params.return_value = {
        'pole_decision': 0, 'pole_max_extra': 0, 'pole_fit_lo': fr - lw,
        'pole_fit_hi': fr + lw}
    panel.on_data_idx_changing()
    assert panel._drawn == (fr - lw, fr + lw)


def test_bifurcated_row_is_flagged_not_rejected():
    """Nothing is rejected automatically: a bifurcated row is flagged."""
    fr, Qr, n = 400e6, 2e4, 400
    lw = fr / Qr
    rng = np.random.default_rng(7)
    ff = np.linspace(fr - 5 * lw, fr + 5 * lw, n)
    bg = dict(g0 = 1 + 0j, tau = 0., g1 = 0.)
    res = [dict(fr = fr, Qr = Qr, amp = 0.6, phi = 0., a = 1.)]
    z = poleinv.model(ff, bg, res, fr)
    z = z + 1e-3 * (rng.normal(size = n) + 1j * rng.normal(size = n))
    cal = poleinv.calibrate(ff, z, fr)
    if cal['flags']['bifurcated'][1]:
        assert cal['status'] == 'flagged'
    assert cal['status'] != 'rejected'


def test_panel_shows_flag_banner_window_and_legend(qt_app):
    """A flagged row says FLAGGED in the banner and the plot title; the
    fit window is shaded; the plots have legends naming the curves and
    lines."""
    ff, z, fr, lw = _double()
    table = poleinv.fit_pole_step(ff, z, fr, fr, np.array([fr]),
                                  np.array([]), np.array([]), 1, 0, 3.)
    flagged = list(table)
    flagged[3] = poleinv.STATUS.index('flagged')
    flagged[4] = 1 << poleinv.FLAG_NAMES.index('lineshape')
    zt = np.full(50, z[len(z) // 2])
    panel = _panel(qt_app, [(ff, z, zt, tuple(flagged))])
    panel.update_plots()
    assert panel._banner.text() == 'FLAGGED: lineshape'
    assert 'FLAGGED' in panel._plot_amp.titleLabel.text
    assert panel._window.isVisible()
    lo, hi = panel._window.getRegion()
    assert hi - lo < 0.5 * (ff[-1] - ff[0]) * 1e-3
    key = panel._key.text()
    for name in ('sweep, fitted', 'sweep, not fitted', 'timestream', 'tone',
                 'target fr', 'listed neighbor fr', 'unlisted fr',
                 'forced fr', 'fit range', 'pole model alone',
                 'calibration curve'):
        assert name in key
    ok = _panel(qt_app, [_row()])
    ok.update_plots()
    assert ok._banner.text() == 'OK'
    assert 'FLAGGED' not in ok._plot_amp.titleLabel.text


def test_review_flagged_only_or_all(monkeypatch):
    """review='flagged' opens the window on the flagged rows only (none:
    no window); 'all' on every row, flagged first."""
    from citkid.pipeline.interactive import pole
    seen = {}
    monkeypatch.setattr(pole, 'run_interactive',
                        lambda AR, **kw: seen.setdefault('rows',
                                                         kw['data_idxs']))

    class _DS:
        pole_status = [0, 1, 0, 1]
        res_idxs = np.arange(4)

        def saved_row_mask(self, name):
            return np.ones(4, bool)
    AR = SimpleNamespace(DS = _DS())
    pole.run_pole_review(AR, fit_first = False)
    assert seen.pop('rows') == [1, 3]
    pole.run_pole_review(AR, fit_first = False, review = 'all')
    assert seen.pop('rows') == [1, 3, 0, 2]
    AR.DS.pole_status = [0, 0, 0, 0]
    assert pole.run_pole_review(AR, fit_first = False) is None
    assert 'rows' not in seen
    import pytest
    with pytest.raises(ValueError, match = 'review'):
        pole.run_pole_review(AR, fit_first = False, review = 'some')


def test_review_window_shows_saved_fits_on_navigation(qt_app, monkeypatch):
    """The review window's panels show a row's saved outputs when moving
    to it, prefetched or not: no refit, nothing left to save."""
    from citkid.pipeline.interactive import pole
    from citkid.pipeline.interactive.core import InteractiveAnalysisWindow
    seen = {}
    monkeypatch.setattr(pole, 'run_interactive',
                        lambda AR, **kw: seen.update(kw))
    AR = SimpleNamespace(DS = SimpleNamespace(
        pole_status = [1], res_idxs = np.arange(1),
        saved_row_mask = lambda name: np.ones(1, bool)))
    pole.run_pole_review(AR, fit_first = False)
    assert seen['window_cls'] is pole._ReviewWindow
    added = []
    monkeypatch.setattr(InteractiveAnalysisWindow, '_add_panel',
                        lambda self, panel: added.append(panel))
    panel = SimpleNamespace(show_saved_on_nav = False)
    pole._ReviewWindow._add_panel(
        pole._ReviewWindow.__new__(pole._ReviewWindow), panel)
    assert panel.show_saved_on_nav and added == [panel]

    def fake_panel(show_saved):
        p = MagicMock()
        p.steps = [SimpleNamespace(func_type = 'per-row')]
        p._dirty = False
        p.show_saved_on_nav = show_saved
        p._outputs_exist.return_value = True
        return p
    review, plain = fake_panel(True), fake_panel(False)
    win = SimpleNamespace(
        _current_di = 0, _data_idxs = [0, 1], _nav_pos = 0,
        _prefetch_thread = None, _prefetching_idx = None,
        _prefetched_idx = None, panels = [review, plain],
        _confirm_stale_downstream_before_leave = lambda: True,
        _update_marks_label = lambda: None,
        _update_nav_label = lambda: None, _prefetch_next = lambda: None)
    InteractiveAnalysisWindow._on_data_idx_changed(win, 1)
    review.refresh_plots.assert_called_once()
    review.run_steps.assert_not_called()
    plain.run_steps.assert_called_once()     # not prefetched: reruns


def test_save_outputs_of_steps_not_executed(qt_app):
    """A row marked bad while its saved fit was shown (its steps never ran
    in this runner) writes the in-memory bad outputs directly instead of
    failing; executed steps save through the runner."""
    from citkid.pipeline.interactive.core import StepPanel
    ran = SimpleNamespace(name = 'fit_gain', func_type = 'per-row',
                          return_names = ('p_amp', 'p_phase'))
    shown = SimpleNamespace(name = 'fit_pole', func_type = 'per-row',
                            return_names = ('pole_res',))
    AR = MagicMock()
    AR._step_state = {'fit_gain': {}}
    panel = SimpleNamespace(AR = AR, steps = [ran, shown], data_idx = 3,
                            _dirty = True,
                            get_params_for_step = lambda step: {})
    StepPanel.save_outputs(panel)
    AR.save_step_outputs.assert_called_once_with(ran, data_idx = 3)
    names, kw = AR.DS.write_params.call_args
    assert names == (['pole_res'],) and list(kw['data_idx']) == [3]
    assert panel._dirty is False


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
