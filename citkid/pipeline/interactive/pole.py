"""
Interactive review of the pole-inversion calibration
(``pipeline/templates/analysis_ts_pole.yaml``, ``citkid.xcal.poleinv``).

``PoleFitPanel`` covers ``fit_pole`` and ``get_pole_theta_offset``:

- Left: ``20 log10 |zf_rmv|`` against frequency, with the calibration curve
  (red: the N-pole model times the lineshape correction; dashed grey: the
  model alone), each fitted resonance (vertical lines: target red, listed
  neighbors orange, unlisted ones purple, forced ones grey) and the tone
  (green).
- Middle: the IQ loop with the calibration curve, the model alone, and the
  timestream cloud.
- Right: the residual of the model alone and of the calibration curve, in
  units of the sweep noise (from second differences), against frequency.

Controls: the per-row decision (``pole_decision``): auto, single (target
only), two / three / four resonances (e.g. to mark a row as double), keep
(auto, but a bifurcated row is flagged instead of rejected) or reject; and
the most unlisted resonances searched for (``pole_max_extra``). The status
line shows the row's status, its bad flags, and the fit's summary.

What the decision can and can't do: it settles how many resonances the
sweep holds (a person can tell a neighbor from background curvature), and
whether to keep the row. It can't make a row with a driven neighbor
(another tone within a few linewidths) right: there the sweep does not hold
the information, and the best-looking fit was often the wrong one in
simulation. Reject such rows, or re-measure them.

``run_pole_review(AR)`` fits every row automatically first, then opens the
window on the flagged and rejected rows first.
"""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets

from .core import register_panel, StepPanel, run_interactive, \
    _density_subsample
from . import gain  # noqa: F401 (registers GainFitPanel)
from citkid.xcal import poleinv

# Decision box entries: label, pole_decision code
_DECISIONS = (('auto', 0), ('single', 1), ('two', 2), ('three', 3),
              ('four', 4), ('keep', -2), ('reject', -1))
# Marker colors per resonance kind (target, listed, unlisted, forced)
_KIND_COLORS = ((230, 60, 60), (255, 150, 40), (170, 90, 220),
                (150, 150, 150))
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
        Build the decision box, the max-extra spinbox, the buttons, the
        status label, and the amplitude, IQ and residual plots.
        """
        root, ctrl = self._side_column()
        self._decision = QtWidgets.QComboBox()
        for label, _ in _DECISIONS:
            self._decision.addItem(label)
        self._decision.setToolTip(
            'auto: listed neighbors plus unlisted resonances the fit '
            'finds\nsingle: the target only\ntwo/three/four: that many '
            'resonances (e.g. mark a double)\nkeep: auto, but a bifurcated '
            'row is not rejected\nreject: mark the row rejected')
        self._set_decision(self._get_initial_user_param(
            'fit_pole', 'pole_decision', self.data_idx, fallback = 0))
        self._side_row(ctrl, 'decision:', self._decision)

        self._extra_spin = QtWidgets.QSpinBox()
        self._extra_spin.setRange(0, poleinv.NMAX - 1)
        self._extra_spin.setValue(int(self._get_initial_user_param(
            'fit_pole', 'pole_max_extra', self.data_idx, fallback = 0)))
        self._extra_spin.setToolTip(
            'most unlisted resonances searched for (auto)')
        self._side_row(ctrl, 'max extra:', self._extra_spin)

        self._run_btn = QtWidgets.QPushButton('Run')
        self._run_btn.setToolTip('Run this panel and the panels after it')
        self._run_btn.clicked.connect(lambda: self.run_from_here.emit())
        ctrl.addWidget(self._run_btn)
        self._save_btn = QtWidgets.QPushButton('Save')
        self._save_btn.clicked.connect(self._on_save_clicked)
        ctrl.addWidget(self._save_btn)
        self._bad_btn = QtWidgets.QPushButton('Bad Data')
        self._bad_btn.setToolTip(
            'Mark this index as bad: no calibration (rejected)')
        self._bad_btn.clicked.connect(self._on_bad_data_clicked)
        ctrl.addWidget(self._bad_btn)
        self._status_label = QtWidgets.QLabel('\u2014')
        self._status_label.setWordWrap(True)
        ctrl.addWidget(self._status_label)
        ctrl.addStretch()
        self._param_cache = {}

        self._gw = self._plot_widget(340)
        root.addWidget(self._gw, stretch = 1)
        self._plot_amp = self._gw.addPlot(row = 0, col = 0,
                                          title = 'Sweep and model')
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

        data_brush = pg.mkBrush(100, 180, 255, 210)
        ts_brush = pg.mkBrush(160, 220, 160, 120)
        model_pen = pg.mkPen(color = (230, 60, 60), width = 2)
        bare_pen = pg.mkPen(color = (150, 150, 150), width = 1,
                            style = pg.QtCore.Qt.PenStyle.DashLine)
        self._amp_data = self._plot_amp.plot(
            pen = None, symbolBrush = data_brush, symbolPen = None,
            symbolSize = 4)
        self._amp_bare = self._plot_amp.plot(pen = bare_pen)
        self._amp_model = self._plot_amp.plot(pen = model_pen)
        self._iq_data = self._plot_iq.plot(
            pen = None, symbolBrush = data_brush, symbolPen = None,
            symbolSize = 4)
        self._iq_ts = self._plot_iq.plot(
            pen = None, symbolBrush = ts_brush, symbolPen = None,
            symbolSize = 2)
        self._iq_bare = self._plot_iq.plot(pen = bare_pen)
        self._iq_model = self._plot_iq.plot(pen = model_pen)
        self._res_bare = self._plot_res.plot(pen = bare_pen)
        self._res_curve = self._plot_res.plot(
            pen = pg.mkPen(color = (100, 180, 255), width = 1))
        self._lines = []

    # ------------------------------------------------------------------
    # StepPanel interface
    # ------------------------------------------------------------------
    def _set_decision(self, code):
        """
        Show a decision code in the box (unknown codes: auto).

        Parameters:
        code (int or None): ``pole_decision``.
        """
        codes = [c for _, c in _DECISIONS]
        try:
            i = codes.index(int(code))
        except (TypeError, ValueError):
            i = 0
        self._decision.blockSignals(True)
        self._decision.setCurrentIndex(i)
        self._decision.blockSignals(False)

    def decision(self):
        """
        Return the decision code in the box.

        Returns:
        code (int): ``pole_decision``.
        """
        return _DECISIONS[self._decision.currentIndex()][1]

    def on_data_idx_changing(self):
        """
        Restore the decision and max-extra of the new row: session cache,
        then the DataSet or YAML.
        """
        self._autorange_next = True
        di = self.data_idx
        if di in self._param_cache:
            code, extra = self._param_cache[di]
        else:
            code = self._get_initial_user_param('fit_pole', 'pole_decision',
                                                di, fallback = 0)
            extra = self._get_initial_user_param('fit_pole',
                                                 'pole_max_extra', di,
                                                 fallback = None)
        self._set_decision(code)
        if extra is not None:
            self._extra_spin.blockSignals(True)
            self._extra_spin.setValue(int(extra))
            self._extra_spin.blockSignals(False)

    def run_steps(self, save = False):
        """
        Remember the row's decision for this session, then run.

        Parameters:
        save (bool): Passed to ``StepPanel.run_steps``. Default False.

        Returns:
        ok (bool): True if all steps succeeded.
        """
        self._param_cache[self.data_idx] = (self.decision(),
                                            self._extra_spin.value())
        return super().run_steps(save = save)

    def get_params_for_step(self, step):
        """
        Return the decision and max-extra for fit_pole.

        Parameters:
        step (plStep): The step about to be executed.

        Returns:
        params (dict): ``pole_decision`` and ``pole_max_extra`` for
            fit_pole, else {}.
        """
        if step.name == 'fit_pole':
            return dict(pole_decision = int(self.decision()),
                        pole_max_extra = int(self._extra_spin.value()))
        return {}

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
        fk = (ff - f0) * 1e-3
        self._plot_amp.setLabel(
            'bottom', f'(f \u2212 {f0 * 1e-6:.2f} MHz) (kHz)')
        self._plot_res.setLabel(
            'bottom', f'(f \u2212 {f0 * 1e-6:.2f} MHz) (kHz)')
        self._amp_data.setData(fk, 20 * np.log10(np.abs(zr)))
        self._iq_data.setData(zr.real, zr.imag)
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
            return
        try:
            corr = np.asarray(DS.pole_corr[di], dtype = float)
        except Exception:
            corr = None  # a store fitted before the lineshape correction
        line = pg.InfiniteLine((ft - f0) * 1e-3, angle = 90,
                               pen = pg.mkPen((60, 180, 60), width = 2))
        self._plot_amp.addItem(line)
        self._lines.append(line)
        if target < 0:
            self._clear_model()
            self._status_label.setText('No calibration (marked bad)')
            return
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

    def _clear_model(self):
        """
        Blank the model curves, the residual and the timestream.
        """
        for curve in (self._amp_model, self._iq_model, self._res_curve,
                      self._amp_bare, self._iq_bare, self._res_bare,
                      self._iq_ts):
            curve.setData([], [])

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
        for curve in (self._amp_data, self._iq_data):
            curve.setData([], [])
        self._clear_model()
        for line in self._lines:
            self._plot_amp.removeItem(line)
        self._lines = []
        self._status_label.setText('\u2014')

    def _nan_outputs(self):
        """
        Return bad-data placeholders: no resonances, target -1, status
        rejected.

        Returns:
        outputs (dict): every output of fit_pole and
            get_pole_theta_offset.
        """
        res, bg, target, status, flags, info, radius, corr = \
            poleinv._nan_table()
        return dict(pole_res = res, pole_bg = bg, pole_target = target,
                    pole_status = status, pole_flags = flags,
                    pole_info = info, circ_radius = radius, pole_corr = corr,
                    theta_phase_offset = np.nan)


def review_order(DS):
    """
    Rows in review order: flagged and rejected rows first (by row), then
    the rest.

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
        (rest if status == 0 else first).append(row)
    return first + rest, len(first)


def run_pole_review(AR, title = 'Pole-inversion calibration', ui_scale = 1.0,
                    plot_scale = 1.0, fit_first = True):
    """
    Fit every row automatically, then open the review window on the
    flagged and rejected rows first.

    Parameters:
    AR (AnalysisRunner): runner with the 'ts_pole' analysis
        (``analysis_ts_pole.yaml``).
    title (str): window title.
    ui_scale, plot_scale (float): see ``run_interactive``.
    fit_first (bool): If True (default), run the rows not yet fitted in
        batch first (``AR.execute_remaining``), so the rows can be ordered.

    Returns:
    window (InteractiveAnalysisWindow): the window, after it is closed.
    """
    if fit_first:
        AR.execute_remaining(verbose = True)
    rows, n_first = review_order(AR.DS)
    print(f'{n_first} flagged or rejected row(s) first, then '
          f'{len(rows) - n_first} ok')
    return run_interactive(AR, panels = list(_POLE_PANELS), start_idx = 0,
                           data_idxs = rows, title = title,
                           ui_scale = ui_scale, plot_scale = plot_scale)
