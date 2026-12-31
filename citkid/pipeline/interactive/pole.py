"""
Interactive review of the pole-inversion calibration
(``pipeline/templates/analysis_ts_pole.yaml``, ``citkid.xcal.poleinv``).

``PoleFitPanel`` covers ``fit_pole`` and ``get_pole_theta_offset``:

- A banner at the top of the controls: FLAGGED (orange, with the bad
  flags), OK (green), or REJECTED (red: only rows rejected by an older
  version, or marked bad).
- Left: ``20 log10 |zf_rmv|`` against frequency, with the calibration curve
  (red: the pole model times the lineshape correction), the pole model
  alone (dashed grey), each fitted resonance (dashed vertical lines: target
  red, listed neighbors orange, unlisted ones purple, forced ones grey),
  the tone (solid green) and the fit range (shaded blue: the points the
  fit used; the points outside are grey). A key under the plots names
  every color and line.
- Middle: the IQ loop with the same curves (fitted points blue, the rest
  grey) and the timestream cloud.
- Right: the residual of each curve, in units of the sweep noise (from
  second differences), against frequency.

Controls:

- resonances (``pole_decision`` as a count): exactly how many resonances
  the model has. 1: the target only; more: the listed neighbors closest
  to the tone first, then the best unlisted ones. It starts at what the
  automatic fit chose (``pole_decision`` auto and ``pole_max_extra``,
  used by the script, are not shown).
- fit range (``pole_fit_lo``, ``pole_fit_hi``): hold Shift and drag in
  the sweep plot (as in the IQ fit panel) to choose the points fitted,
  then Run. The model, the lineshape correction and the checks use only
  that range, so a neighbor outside it is neither fitted nor copied by
  the correction. Reset Mask: the whole fine sweep. A refit here uses the
  drawn range or the whole sweep, never the script's fit window
  (``pole_fit_span_lw``, ``FIT_SPAN_LW``), which is for the automatic
  fit only; a row fitted with it shows that range shaded until refitted.
- lineshape correction (``pole_correct``, on by default): untick to use
  the pole model alone for the row (the red curve is then the model).

Nothing is rejected automatically: a row that cannot be recovered is
marked bad by hand (Bad Data). A row with a driven neighbor (another tone
within a few linewidths) can't be made right by any choice here: the sweep
does not hold the information.

``run_pole_review(AR, review)`` fits every row automatically first, then
opens the window on the flagged rows only, or on every row with the
flagged ones first.
"""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets

from .core import register_panel, StepPanel, run_interactive, \
    _density_subsample, InteractiveAnalysisWindow
from . import gain  # noqa: F401 (registers GainFitPanel)
# the IQ fit panel's Shift + drag mask, so both are drawn the same way
from .fit_iq import _MaskViewBox
from citkid.xcal import poleinv

# Marker colors per resonance kind (target, listed, unlisted, forced)
_KIND_COLORS = ((230, 60, 60), (255, 150, 40), (170, 90, 220),
                (150, 150, 150))
_KIND_LABELS = ('target fr', 'listed neighbor fr', 'unlisted fr',
                'forced fr')
_TONE_COLOR = (60, 180, 60)
_WINDOW_BRUSH = (80, 140, 255, 35)
_FITTED_COLOR = (100, 180, 255)
_EXCL_COLOR = (170, 170, 170)
_TS_COLOR = (160, 220, 160)
_MODEL_COLOR = (230, 60, 60)
_BARE_COLOR = (150, 150, 150)


def _key_html():
    """
    The key under the plots: what each color and line style is.

    Returns:
    html (str): one line of colored symbols and names.
    """
    hexc = lambda c: '#%02x%02x%02x' % tuple(c[:3])
    item = lambda c, sym, name: (f'<span style="color:{hexc(c)}">{sym}</span>'
                                 f'&nbsp;{name}')
    parts = [item(_FITTED_COLOR, '\u25cf', 'sweep, fitted'),
             item(_EXCL_COLOR, '\u25cf', 'sweep, not fitted'),
             item(_TS_COLOR, '\u25cf', 'timestream'),
             item(_MODEL_COLOR, '\u2501\u2501',
                  'calibration curve (model \u00d7 correction)'),
             item(_BARE_COLOR, '- - -', 'pole model alone'),
             item(_TONE_COLOR, '\u2503', 'tone')]
    parts += [item(c, '\u250a', name)
              for c, name in zip(_KIND_COLORS, _KIND_LABELS)]
    parts.append(item(_WINDOW_BRUSH[:3], '\u2588',
                      'fit range (Shift + drag to draw, then Run)'))
    return '&nbsp;&nbsp; '.join(parts)
# Banner per status: text color, background
_BANNER = {'ok': ('#ffffff', '#2e8b3a'), 'flagged': ('#000000', '#ffa500'),
           'rejected': ('#ffffff', '#c0392b')}
REVIEW_MODES = ('flagged', 'all')
_POLE_PANELS = [('fit_gain',), ('fit_pole', 'get_pole_theta_offset')]


def summary_text(res, info, status, flags, ft):
    """
    One-line summary of a row's pole calibration.

    Parameters:
    res, info: ``pole_res``, ``pole_info`` of the row.
    status (int): ``pole_status``.
    flags (int): ``pole_flags``.
    ft (float): tone, Hz.

    Returns:
    text (str): e.g. 'flagged: driven_neighbor | 2 resonances (target +
        1 listed + 0 unlisted) | a 0.41, nrmse 0.004, lineshape 0.012,
        tone -0.30 lw'.
    """
    info = dict(zip(poleinv.INFO_COLS, np.asarray(info, float)))
    shape = info.get('lineshape', np.nan)
    bad = poleinv.flag_names(int(flags))
    n = int(np.isfinite(np.asarray(res, float)[:, 0]).sum())
    head = poleinv.STATUS[int(status)] + (': ' + ', '.join(bad) if bad
                                          else '')
    return (f"{head} | {n} resonance{'s' if n != 1 else ''} (target + "
            f"{int(info['n_listed'])} listed + {int(info['n_extra'])} "
            f"unlisted) | a {info['a']:.2f}, nrmse {info['nrmse']:.4f}, "
            f"lineshape {shape:.3f}, tone {info['tone_linewidths']:+.2f} lw")


@register_panel('fit_pole', 'get_pole_theta_offset')
class PoleFitPanel(StepPanel):
    """
    Panel for the fit_pole + get_pole_theta_offset steps (see the module
    docstring).

    Parameters:
    AR (AnalysisRunner): The analysis runner.
    step_names (tuple of str): Step names handled by this panel.
    data_idx (int or None): Initial data index.
    parent (QWidget or None): Parent widget.
    """

    def setup_ui(self):
        """
        Build the status banner, the resonance-count spinbox, the
        correction box, the fit range label, the buttons, the status label,
        and
        the amplitude, IQ and residual plots with the key under them.
        """
        root, ctrl = self._side_column()
        self._banner = QtWidgets.QLabel('\u2014')
        self._banner.setWordWrap(True)
        self._banner.setMargin(4)
        font = self._banner.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.3)
        self._banner.setFont(font)
        ctrl.addWidget(self._banner)
        self._count_spin = QtWidgets.QSpinBox()
        self._count_spin.setRange(1, poleinv.NMAX)
        self._count_spin.setToolTip(
            'how many resonances the model has, exactly (then Run). 1: the '
            'target only. More: the listed neighbors closest to the tone '
            'first, then the best unlisted ones in the sweep. Starts at '
            'what the automatic fit chose')
        self._set_count(self._initial_count(self.data_idx))
        self._side_row(ctrl, 'resonances:', self._count_spin)

        self._correct_box = QtWidgets.QCheckBox('lineshape correction')
        self._set_correct(self._get_initial_user_param(
            'fit_pole', 'pole_correct', self.data_idx, fallback = 1))
        self._correct_box.setToolTip(
            'Fit the lineshape correction (red curve = pole model x '
            'correction). It follows amplifier compression and lineshape '
            'distortion; it makes background structure fixed in frequency '
            '(a ripple, a neighbor outside the model) worse. Off: the pole '
            'model alone (then Run)')
        ctrl.addWidget(self._correct_box)

        # A fit range drawn by hand: Shift + drag in the sweep plot (as in
        # the IQ fit panel); none: the whole sweep
        self._drawn = None
        self._range_label = QtWidgets.QLabel('fit range: whole sweep')
        self._range_label.setWordWrap(True)
        self._range_label.setToolTip(
            'Hold Shift and drag in the sweep plot to choose the points '
            'fitted (then Run): the model, the lineshape correction and '
            'the checks use only that range')
        ctrl.addWidget(self._range_label)
        self._clear_btn = QtWidgets.QPushButton('Reset Mask')
        self._clear_btn.setToolTip(
            'Forget the drawn range: fit the whole sweep (then Run)')
        self._clear_btn.clicked.connect(self._clear_drawn)
        ctrl.addWidget(self._clear_btn)

        self._run_btn = QtWidgets.QPushButton('Run')
        self._run_btn.setToolTip('Run this panel and the panels after it')
        self._run_btn.clicked.connect(lambda: self.run_from_here.emit())
        ctrl.addWidget(self._run_btn)
        self._save_btn = QtWidgets.QPushButton('Save')
        self._save_btn.clicked.connect(self._on_save_clicked)
        ctrl.addWidget(self._save_btn)
        self._bad_btn = QtWidgets.QPushButton('Bad Data')
        self._bad_btn.setToolTip(
            'Mark this tone bad: no calibration (for a row that cannot be '
            'recovered)')
        self._bad_btn.clicked.connect(self._on_bad_data_clicked)
        ctrl.addWidget(self._bad_btn)
        self._status_label = QtWidgets.QLabel('\u2014')
        self._status_label.setWordWrap(True)
        ctrl.addWidget(self._status_label)
        ctrl.addStretch()
        self._param_cache = {}

        self._gw = self._plot_widget(340)
        # The plots, with one key line under them (a legend inside a plot
        # covers the data)
        box = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)
        col.addWidget(self._gw, stretch = 1)
        self._key = QtWidgets.QLabel(_key_html())
        self._key.setWordWrap(True)
        self._key.setTextFormat(pg.QtCore.Qt.TextFormat.RichText)
        col.addWidget(self._key)
        root.addWidget(box, stretch = 1)
        self._plot_amp = self._gw.addPlot(row = 0, col = 0,
                                          title = 'Sweep and model',
                                          viewBox = _MaskViewBox())
        self._plot_amp.setLabel('left', '|S21| (dB)')
        self._plot_amp.showGrid(x = True, y = True, alpha = 0.3)
        self._plot_iq = self._gw.addPlot(row = 0, col = 1, title = 'IQ loop')
        self._plot_iq.setLabel('left', 'Q')
        self._plot_iq.setLabel('bottom', 'I')
        self._plot_iq.showGrid(x = True, y = True, alpha = 0.3)
        self._plot_iq.setAspectLocked(True)
        self._plot_res = self._gw.addPlot(row = 0, col = 2,
                                          title = 'Residual / sweep noise')
        self._plot_res.setLabel('left', '|z - model| / \u03c3')
        self._plot_res.showGrid(x = True, y = True, alpha = 0.3)
        self._scale_plot_fonts(self._plot_amp, self._plot_iq, self._plot_res)

        data_brush = pg.mkBrush(*_FITTED_COLOR, 210)
        excl_brush = pg.mkBrush(*_EXCL_COLOR, 160)
        ts_brush = pg.mkBrush(*_TS_COLOR, 120)
        model_pen = pg.mkPen(color = _MODEL_COLOR, width = 2)
        bare_pen = pg.mkPen(color = _BARE_COLOR, width = 1,
                            style = pg.QtCore.Qt.PenStyle.DashLine)
        # The points fitted, shaded behind the data; Shift + drag draws a
        # fit range
        self._window = pg.LinearRegionItem(
            values = (0, 0), movable = False, brush = pg.mkBrush(
                *_WINDOW_BRUSH), pen = pg.mkPen((80, 140, 255, 220),
                                                width = 1))
        self._window.setZValue(-10)
        self._window.hide()
        self._plot_amp.getViewBox().sig_range_selected.connect(
            self._on_range_selected)
        self._region_updating = False
        self._f0 = None
        self._plot_amp.addItem(self._window)
        self._amp_data = self._plot_amp.plot(
            pen = None, symbolBrush = data_brush, symbolPen = None,
            symbolSize = 4)
        self._amp_excl = self._plot_amp.plot(
            pen = None, symbolBrush = excl_brush, symbolPen = None,
            symbolSize = 3)
        self._amp_bare = self._plot_amp.plot(pen = bare_pen)
        self._amp_model = self._plot_amp.plot(pen = model_pen)
        self._iq_data = self._plot_iq.plot(
            pen = None, symbolBrush = data_brush, symbolPen = None,
            symbolSize = 4)
        self._iq_excl = self._plot_iq.plot(
            pen = None, symbolBrush = excl_brush, symbolPen = None,
            symbolSize = 3)
        self._iq_ts = self._plot_iq.plot(
            pen = None, symbolBrush = ts_brush, symbolPen = None,
            symbolSize = 2)
        self._iq_bare = self._plot_iq.plot(pen = bare_pen)
        self._iq_model = self._plot_iq.plot(pen = model_pen)
        self._res_bare = self._plot_res.plot(pen = bare_pen)
        self._res_curve = self._plot_res.plot(pen = model_pen)
        self._lines = []

    # ------------------------------------------------------------------
    # StepPanel interface
    # ------------------------------------------------------------------
    def _initial_count(self, di):
        """
        The number of resonances a row starts with: a count chosen before
        (``pole_decision`` >= 1), else the number the automatic fit used,
        else 1.

        Parameters:
        di (int): row.

        Returns:
        n (int): 1 to ``NMAX``.
        """
        try:
            code = int(self._get_initial_user_param(
                'fit_pole', 'pole_decision', di, fallback = 0))
        except (TypeError, ValueError):
            code = 0
        if code >= 1:
            return min(code, poleinv.NMAX)
        try:
            res = np.asarray(self.AR.DS.pole_res[di], dtype = float)
            n = int(np.isfinite(res.reshape(-1, res.shape[-1])[:, 0]).sum())
        except Exception:
            n = 0
        return int(np.clip(n, 1, poleinv.NMAX))

    def _set_count(self, n):
        """
        Show a number of resonances in its box.

        Parameters:
        n (int): 1 to ``NMAX``.
        """
        self._count_spin.blockSignals(True)
        self._count_spin.setValue(int(n))
        self._count_spin.blockSignals(False)

    def decision(self):
        """
        Return the number of resonances in the box, as a decision code.

        Returns:
        code (int): ``pole_decision`` (1 single, n >= 2 exactly n).
        """
        return int(self._count_spin.value())

    def _set_correct(self, value):
        """
        Tick the lineshape correction box (unset or NaN: ticked).

        Parameters:
        value (int, bool, float or None): ``pole_correct``.
        """
        self._correct_box.blockSignals(True)
        self._correct_box.setChecked(poleinv.correct_param(value))
        self._correct_box.blockSignals(False)

    def on_data_idx_changing(self):
        """
        Restore the resonance count, drawn range and correction of the
        new row: session cache, then the DataSet or YAML (the count: what
        the automatic fit used).
        """
        self._autorange_next = True
        di = self.data_idx
        if di in self._param_cache:
            count, drawn, correct = self._param_cache[di]
        else:
            get = lambda name, fb: self._get_initial_user_param(
                'fit_pole', name, di, fallback = fb)
            count = self._initial_count(di)
            drawn = poleinv.fit_range_param(get('pole_fit_lo', 0.),
                                            get('pole_fit_hi', 0.))
            correct = get('pole_correct', 1)
        self._set_correct(correct)
        self._set_count(count)
        self._set_drawn(drawn)

    def _set_drawn(self, drawn, pending = False):
        """
        Keep a drawn fit range for the row and say so beside the controls.

        Parameters:
        drawn (tuple or None): (lo, hi), Hz; None: the whole sweep.
        pending (bool): True if it was just drawn and not yet run.
        """
        self._drawn = drawn
        if drawn is None:
            self._range_label.setText('fit range: whole sweep'
                                      + (' (Run to refit)' if pending
                                         else ''))
            return
        f0 = self._f0 if self._f0 is not None else 0.5 * sum(drawn)
        self._range_label.setText(
            f'fit range: drawn, {(drawn[0] - f0) * 1e-3:.1f} to '
            f'{(drawn[1] - f0) * 1e-3:.1f} kHz'
            + (' (Run to refit)' if pending else ''))

    def _on_range_selected(self, lo, hi):
        """
        Take a Shift + drag range in the sweep plot as the row's fit range
        (used at the next Run); the shading follows the drag.

        Parameters:
        lo, hi (float): the range, kHz from the plot's centre frequency.
        """
        if self._f0 is None:
            return
        self._region_updating = True
        self._window.setRegion((lo, hi))
        self._region_updating = False
        self._window.show()
        self._set_drawn((self._f0 + lo * 1e3, self._f0 + hi * 1e3),
                        pending = True)

    def _clear_drawn(self):
        """
        Forget the row's drawn fit range: the whole sweep is fitted at the
        next Run.
        """
        self._set_drawn(None, pending = True)

    def run_steps(self, save = False):
        """
        Remember the row's choices for this session, then run.

        Parameters:
        save (bool): Passed to ``StepPanel.run_steps``. Default False.

        Returns:
        ok (bool): True if all steps succeeded.
        """
        self._param_cache[self.data_idx] = (self.decision(),
                                            self._drawn,
                                            self._correct_box.isChecked())
        ok = super().run_steps(save = save)
        self._set_drawn(self._drawn)
        return ok

    def get_params_for_step(self, step):
        """
        Return the number of resonances (an exact count), drawn fit range
        and correction switch for fit_pole.

        Parameters:
        step (plStep): The step about to be executed.

        Returns:
        params (dict): ``pole_decision`` (the count), ``pole_max_extra``
            (0: unused with a count), ``pole_fit_span_lw`` (0: no fit
            window in a refit here), ``pole_fit_lo`` and ``pole_fit_hi``
            (Hz, 0 if no range is drawn: the whole sweep),
            ``pole_correct`` (1 or 0) for fit_pole, else {}.
        """
        if step.name == 'fit_pole':
            lo, hi = self._drawn if self._drawn is not None else (0., 0.)
            return dict(pole_decision = int(self.decision()),
                        pole_max_extra = 0,
                        pole_fit_span_lw = 0.,
                        pole_fit_lo = float(lo), pole_fit_hi = float(hi),
                        pole_correct = int(self._correct_box.isChecked()))
        return {}

    def _set_banner(self, status, flags = 0):
        """
        Show the row's status in the banner: FLAGGED (with the bad
        flags), OK, REJECTED, or a plain text for no fit.

        Parameters:
        status (str): 'ok', 'flagged', 'rejected', or another text shown
            plainly (e.g. 'not fitted').
        flags (int): ``pole_flags``.
        """
        if status in _BANNER:
            fg, bg = _BANNER[status]
            text = status.upper()
            if status == 'flagged':
                text += ': ' + ', '.join(poleinv.flag_names(int(flags)))
            self._banner.setText(text)
            self._banner.setStyleSheet(f'color: {fg}; background: {bg};')
            self._plot_amp.setTitle('Sweep and model'
                                    + (' \u2014 FLAGGED'
                                       if status == 'flagged' else ''))
        else:
            self._banner.setText(status)
            self._banner.setStyleSheet('')
            self._plot_amp.setTitle('Sweep and model')

    def update_plots(self):
        """
        Plot the sweep with the model and resonance markers, the IQ loop
        with the model and timestream, and the residual; show the summary.
        """
        di = self.data_idx
        DS = self.AR.DS
        try:
            ff = np.asarray(DS.ff[di], dtype = np.float64)
            zr = np.asarray(DS.zf_rmv[di], dtype = np.complex128)
        except Exception as exc:
            self._status_label.setText(f'Data load error: {exc}')
            return
        f0 = float(np.mean(ff))
        self._f0 = f0
        self._set_drawn(self._drawn)
        fk = (ff - f0) * 1e-3
        self._plot_amp.setLabel(
            'bottom', f'(f \u2212 {f0 * 1e-6:.2f} MHz) (kHz)')
        self._plot_res.setLabel(
            'bottom', f'(f \u2212 {f0 * 1e-6:.2f} MHz) (kHz)')
        self._show_fitted(ff, zr, fk, np.ones(len(ff), bool))
        for line in self._lines:
            self._plot_amp.removeItem(line)
        self._lines = []
        try:
            ft = float(DS.ft[di])
            res = np.asarray(DS.pole_res[di], dtype = float)
            bg = np.asarray(DS.pole_bg[di], dtype = float)
            target = int(DS.pole_target[di])
            status = int(DS.pole_status[di])
            flags = int(DS.pole_flags[di])
            info = np.asarray(DS.pole_info[di], dtype = float)
        except Exception:
            self._clear_model()
            self._status_label.setText('Not fitted')
            self._set_banner('not fitted')
            return
        try:
            corr = np.asarray(DS.pole_corr[di], dtype = float)
        except Exception:
            corr = None  # a store fitted before the lineshape correction
        line = pg.InfiniteLine((ft - f0) * 1e-3, angle = 90,
                               pen = pg.mkPen(_TONE_COLOR, width = 2))
        self._plot_amp.addItem(line)
        self._lines.append(line)
        if target < 0:
            self._clear_model()
            self._status_label.setText('No calibration (marked bad)')
            self._set_banner('rejected')
            self._banner.setText('MARKED BAD: no calibration')
            return
        self._set_banner(poleinv.STATUS[status], flags)
        # The points the fit used: grey outside; the blue region shows
        # them (Shift + drag draws a new range)
        lo, hi = poleinv.fit_window(corr, ft, res, target)
        if not (np.isfinite(lo) and np.isfinite(hi)):
            # no table (a store made before it, or a failed correction):
            # the drawn range if there is one, else the whole sweep
            lo, hi = self._drawn if self._drawn is not None else (
                ff.min(), ff.max())
        # a hair wider than the table's ends, so its end points count
        tol = 1e-6 * (hi - lo)
        self._show_fitted(ff, zr, fk, (ff >= lo - tol) & (ff <= hi + tol))
        self._region_updating = True
        self._window.setRegion(((lo - f0) * 1e-3, (hi - f0) * 1e-3))
        self._region_updating = False
        self._window.show()
        cal = poleinv.from_table(res, bg, target, ft, corr)
        zm = poleinv.sweep_model(ff, cal)
        zb = poleinv.sweep_model(ff, cal, corrected = False)
        self._amp_model.setData(fk, 20 * np.log10(np.abs(zm)))
        self._iq_model.setData(zm.real, zm.imag)
        self._amp_bare.setData(fk, 20 * np.log10(np.abs(zb)))
        self._iq_bare.setData(zb.real, zb.imag)
        sigma = max(poleinv.sweep_noise(zr), 1e-30)
        self._res_curve.setData(fk, np.abs(zr - zm) / sigma)
        self._res_bare.setData(fk, np.abs(zr - zb) / sigma)
        for r in cal['res']:
            color = _KIND_COLORS[int(r['kind']) % len(_KIND_COLORS)]
            line = pg.InfiniteLine((r['fr'] - f0) * 1e-3, angle = 90,
                                   pen = pg.mkPen(color, width = 1,
                                                  style = pg.QtCore.Qt
                                                  .PenStyle.DashLine))
            self._plot_amp.addItem(line)
            self._lines.append(line)
        try:
            zt = np.asarray(DS.zt_rmv[di], dtype = np.complex128)
            zt = _density_subsample(zt[np.isfinite(zt)], n_keep = 4000)
            self._iq_ts.setData(zt.real, zt.imag)
        except Exception:
            self._iq_ts.setData([], [])
        self._status_label.setText(summary_text(res, info, status, flags,
                                                ft))
        if self._autorange_next:
            self._autorange_next = False
            self.autoscale_plots()

    def _show_fitted(self, ff, zr, fk, used):
        """
        Plot the sweep points the fit used in blue and the rest in grey.

        Parameters:
        ff, zr (np.array): sweep frequencies and gain-removed sweep.
        fk (np.array): plotted frequencies, kHz from the centre.
        used (np.array of bool): the points the fit used.
        """
        db = 20 * np.log10(np.abs(zr))
        self._amp_data.setData(fk[used], db[used])
        self._amp_excl.setData(fk[~used], db[~used])
        self._iq_data.setData(zr.real[used], zr.imag[used])
        self._iq_excl.setData(zr.real[~used], zr.imag[~used])

    def _clear_model(self):
        """
        Blank the model curves, the residual and the timestream.
        """
        for curve in (self._amp_model, self._iq_model, self._res_curve,
                      self._amp_bare, self._iq_bare, self._res_bare,
                      self._iq_ts):
            curve.setData([], [])
        self._window.hide()

    def autoscale_plots(self):
        """
        Auto-range the three plots.
        """
        for plot in (self._plot_amp, self._plot_iq, self._plot_res):
            plot.autoRange()

    def clear_plots(self):
        """
        Blank every curve and marker, and reset the status label.
        """
        for curve in (self._amp_data, self._iq_data, self._amp_excl,
                      self._iq_excl):
            curve.setData([], [])
        self._clear_model()
        for line in self._lines:
            self._plot_amp.removeItem(line)
        self._lines = []
        self._status_label.setText('\u2014')
        self._set_banner('\u2014')

    def _nan_outputs(self):
        """
        Return bad-data placeholders: no resonances, target -1, status
        rejected.

        Returns:
        outputs (dict): every output of fit_pole and
            get_pole_theta_offset.
        """
        return bad_outputs()


def bad_outputs():
    """
    The outputs of a row marked bad (Bad Data): no resonances, target -1,
    status rejected.

    Returns:
    outputs (dict): every output of fit_pole and get_pole_theta_offset.
    """
    res, bg, target, status, flags, info, radius, corr = \
        poleinv._nan_table()
    return dict(pole_res = res, pole_bg = bg, pole_target = target,
                pole_status = status, pole_flags = flags,
                pole_info = info, circ_radius = radius, pole_corr = corr,
                theta_phase_offset = np.nan)


def _marked_bad(DS, row):
    """
    True if a row was marked bad (Bad Data: target -1).

    Parameters:
    DS (DataSet): the DataSet.
    row (int): the row.

    Returns:
    bad (bool): False if the DataSet has no ``pole_target``.
    """
    try:
        return int(DS.pole_target[row]) < 0
    except Exception:
        return False


def review_order(DS):
    """
    Rows in review order: flagged rows and those with no calibration
    (rejected by an older version, or not fitted) first, by row, then the
    rest. Rows already marked bad (by hand, or ``mark_bifurcated_bad``)
    are decided, so they go with the rest.

    Parameters:
    DS (DataSet): a DataSet with ``pole_status`` for its rows.

    Returns:
    rows (list of int): every row once.
    n_flagged (int): how many come first.
    """
    have = DS.saved_row_mask('pole_status')
    first, rest = [], []
    for row in range(len(have)):
        status = int(DS.pole_status[row]) if have[row] else -1
        done = status == 0 or (have[row] and _marked_bad(DS, row))
        (rest if done else first).append(row)
    return first + rest, len(first)


def bifurcated_only_rows(DS):
    """
    The rows flagged only ``bifurcated``: the fit succeeded and no other
    check failed.

    Parameters:
    DS (DataSet): a fitted DataSet (``pole_status``, ``pole_flags``,
        ``pole_target``).

    Returns:
    rows (list of int): the rows, not yet marked bad.
    """
    have = DS.saved_row_mask('pole_status')
    only = 1 << poleinv.FLAG_NAMES.index('bifurcated')
    flagged = poleinv.STATUS.index('flagged')
    return [row for row in range(len(have))
            if have[row] and int(DS.pole_status[row]) == flagged
            and int(DS.pole_flags[row]) == only
            and not _marked_bad(DS, row)]


def mark_rows_bad(AR, rows):
    """
    Mark rows bad without the window, as Bad Data does: the bad outputs
    of fit_pole and get_pole_theta_offset are saved, and everything
    computed from them for these rows (later outputs, calibration
    products) is dropped from memory and zarr.

    Parameters:
    AR (AnalysisRunner): runner with the 'ts_pole' analysis.
    rows (list of int): the rows.
    """
    if not len(rows):
        return
    DS = AR.DS
    arr = np.asarray(rows, dtype = np.int32)
    values = bad_outputs()
    producers = {}
    for name in values:
        step = next((s for s in AR.analysis_steps
                     if name in s.return_names), None)
        if step is not None:
            producers[name] = step
    downstream, delete = set(), set()
    for step in {s.name: s for s in producers.values()}.values():
        scope, index = AR._resolve_step_scope(step)
        plan = AR._build_invalidation_plan(step, {}, arr, scope, index)
        downstream.update(plan['memory_invalidate'])
        delete.update(plan['zarr_delete'])
    names = list(producers)
    downstream.difference_update(names)
    delete.difference_update(names)
    DS.invalidate_memory_params(sorted(downstream) + names, data_idx = arr)
    for name in names:
        step = producers[name]
        scope, index = AR._resolve_step_scope(step)
        DS._store_param(name, [values[name]] * len(arr), is_global = False,
                        data_idx = arr, pipeline_scope = scope,
                        step_name = step.name, step_index = index,
                        save = False)
    if delete:
        DS.delete_saved_params(sorted(delete), data_idx = arr)
    for name in names:
        DS._write_per_row_param(name, data_idx = arr)


def mark_bifurcated_bad(AR, reason = 'bifurcated'):
    """
    Mark every row flagged only ``bifurcated`` bad (``mark_rows_bad``)
    and record it in the store's tone marks (global, as Bad Data), so the
    review window skips these rows.

    Parameters:
    AR (AnalysisRunner): runner with the 'ts_pole' analysis, fitted.
    reason (str): the tone marks' reason. Default 'bifurcated'.

    Returns:
    rows (list of int): the rows marked.
    """
    from citkid import daq_layout as dl
    from . import marks
    DS = AR.DS
    rows = bifurcated_only_rows(DS)
    if not rows:
        return rows
    mark_rows_bad(AR, rows)
    root, stage = marks.registry(getattr(DS, 'root', None))
    if root is not None:
        tuning = dl.mark_tuning(root, stage)
        res_idxs = np.asarray(DS.res_idxs[:])
        for row in rows:
            marks.record(root, int(res_idxs[row]), 'bad', reason, stage,
                         'global', tuning)
    return rows


class _ReviewWindow(InteractiveAnalysisWindow):
    """
    The review window: every panel shows a row's saved fit when the row
    is shown (``StepPanel.show_saved_on_nav``), so moving between rows
    never refits or saves; Run refits.
    """

    def _add_panel(self, panel):
        """Add a panel that shows saved fits on navigation."""
        panel.show_saved_on_nav = True
        super()._add_panel(panel)


def run_pole_review(AR, title = 'Pole-inversion calibration', ui_scale = 1.0,
                    plot_scale = 1.0, fit_first = True, review = 'flagged'):
    """
    Fit every row automatically, then open the review window on the
    flagged rows (and those with no calibration): only them, or every row
    with them first.

    Parameters:
    AR (AnalysisRunner): runner with the 'ts_pole' analysis
        (``analysis_ts_pole.yaml``).
    title (str): window title.
    ui_scale, plot_scale (float): see ``run_interactive``.
    fit_first (bool): If True (default), run the rows not yet fitted in
        batch first (``AR.execute_remaining``), so the rows can be ordered.
    review (str): 'flagged' (default): only the flagged rows (no window
        if there are none); 'all': every row, the flagged ones first.

    Returns:
    window (InteractiveAnalysisWindow or None): the window, after it is
        closed; None if there was nothing to review.

    Raises:
    ValueError: if ``review`` is not in ``REVIEW_MODES``.
    """
    if review not in REVIEW_MODES:
        raise ValueError(f'review must be one of {REVIEW_MODES}, not '
                         f'{review!r}')
    if fit_first:
        AR.execute_remaining(verbose = True)
    rows, n_first = review_order(AR.DS)
    if review == 'flagged':
        rows = rows[:n_first]
        print(f'reviewing the {n_first} flagged row(s) of '
              f'{len(AR.DS.res_idxs[:])}')
        if not rows:
            return None
    else:
        print(f'reviewing every row: {n_first} flagged first, then '
              f'{len(rows) - n_first} ok')
    return run_interactive(AR, panels = list(_POLE_PANELS), start_idx = 0,
                           data_idxs = rows, title = title,
                           ui_scale = ui_scale, plot_scale = plot_scale,
                           window_cls = _ReviewWindow)
