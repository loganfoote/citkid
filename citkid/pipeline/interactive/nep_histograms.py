"""
Review window of the NEP from photons (``pipeline.nep_photons``): the
height histogram of each tone with its Gaussian fit and the mean photon
pulse with its exponential, the numbers, bins and fit width to apply to
one tone or all, marking a fit bad with a reason (B), notes (N), and
the tone overview (O) with review limits on the NEP.
"""
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtGui, QtWidgets
from ...qt_compat import add_help
from ...qt_compat import (
    Qt, delete_on_close, fit_window_to_screen, forward_keys, freeze_heights,
    get_qapp, widget_font_stylesheet
)
from ...signal.photons import PPM
from ... import daq_layout as dl
from .marks import ask_note, ask_reason, reason_and_scope, mark_label
from .photon_thresholds import ToneOverviewWindow

OVERVIEW = (('nep', 'NEP at the target wavelength (W/rtHz)'),
            ('sigma_frac', 'Histogram width / mean'),
            ('rate', 'Photons per second'))


class NepHistogramWindow(QtWidgets.QMainWindow):
    """
    Window for reviewing the histogram fits of a photon result.

    Attributes:
    results (dict): row: ``nep_photons.analyze_tone`` result or error.
    thresholds (HistFits): the fit values and marks (changed in place).
    rows, res_idxs (list of int): the tones.
    overview (ToneOverviewWindow or None): the overview, once opened.
    """

    def __init__(
        self, ctx, results, fits, refit, settings, title = 'NEP from photons',
        ui_scale = 1.0, root = None, stage = ''
    ):
        """
        Build the window.

        Parameters:
        ctx (dict): ``nep_photons.tone_context`` output.
        results (dict): ``nep_photons.analyze_result`` output.
        fits (HistFits): the fit values (changed in place).
        refit (callable): function of (rows, fits) returning the new
            results of those rows.
        settings (NepSettings): the wavelengths, for the labels.
        title (str): window title. Default 'NEP from photons'.
        ui_scale (float): font size multiplier. Default 1.0.
        root (zarr.Group or None): the store root, writable, for the
            tone-marks registry. Default None.
        stage (str): the result's path, recorded with the marks.
        """
        super().__init__()
        self.setWindowTitle(title)
        self._ui_scale = float(ui_scale) if ui_scale else 1.0
        if ui_scale and ui_scale != 1.0:
            self.setStyleSheet(widget_font_stylesheet(ui_scale))
        self.root, self.stage = root, stage
        self.ctx = ctx
        self.rows = [int(r) for r in ctx]
        self.res_idxs = [int(ctx[r]['res_idx']) for r in self.rows]
        self.results = dict(results)
        self.thresholds = fits
        self.refit = refit
        self.settings = settings
        self.overview = None
        self._list_rows = []
        self._only_outside = False
        self._include_bad = True
        self._ask_reason = lambda: ask_reason(
            self, f'Mark res {self.res_idxs[self.current()]} bad',
            scope = 'local')
        self._ask_note = lambda: ask_note(
            self, f'Note on res {self.res_idxs[self.current()]}')
        self._build()
        self._fill_list()
        if self.tone_list.count():
            self.tone_list.setCurrentRow(0)
        fit_window_to_screen(self)

    ############################################################################
    def _build(self):
        """
        Build the controls, the list and the plots.
        """
        central = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(central)
        left = QtWidgets.QVBoxLayout()
        self.only_outside = QtWidgets.QCheckBox(
            'Show only flagged tones (outside the overview limits)')
        self.only_outside.toggled.connect(self.set_only_outside)
        left.addWidget(self.only_outside)
        self.include_bad = QtWidgets.QCheckBox('Include tones marked bad')
        self.include_bad.setChecked(True)
        self.include_bad.toggled.connect(self.set_include_bad)
        left.addWidget(self.include_bad)
        self.tone_list = QtWidgets.QListWidget()
        self.tone_list.currentRowChanged.connect(self._on_row_changed)
        forward_keys(self.tone_list, self)
        left.addWidget(self.tone_list, stretch = 1)
        box = QtWidgets.QGroupBox('Histogram fit')
        form = QtWidgets.QFormLayout(box)
        self.nbins_box = QtWidgets.QSpinBox()
        self.nbins_box.setRange(10, 1000)
        self.nsig_box = QtWidgets.QDoubleSpinBox()
        self.nsig_box.setRange(0.5, 10.)
        self.nsig_box.setDecimals(2)
        self.nsig_box.setSingleStep(0.25)
        form.addRow('bins', self.nbins_box)
        form.addRow('fit width (sigma)', self.nsig_box)
        scope = QtWidgets.QHBoxLayout()
        self.scope_tone = QtWidgets.QRadioButton('Apply to this tone')
        self.scope_all = QtWidgets.QRadioButton('Apply to all tones')
        self.scope_tone.setChecked(True)
        scope.addWidget(self.scope_tone)
        scope.addWidget(self.scope_all)
        form.addRow(scope)
        self.apply_btn = QtWidgets.QPushButton('Apply (Ctrl+R)')
        self.apply_btn.clicked.connect(self.apply)
        QtWidgets.QShortcut(QtGui.QKeySequence('Ctrl+R'), self, self.apply)
        form.addRow(self.apply_btn)
        left.addWidget(box)
        self.bad_btn = QtWidgets.QPushButton('Mark fit bad (B)')
        self.bad_btn.clicked.connect(self.toggle_bad)
        self.note_btn = QtWidgets.QPushButton('Add note (N)')
        self.note_btn.clicked.connect(self.add_note)
        self.overview_btn = QtWidgets.QPushButton('Overview (O)')
        self.overview_btn.clicked.connect(self.open_overview)
        self.done_btn = QtWidgets.QPushButton('Done')
        self.done_btn.clicked.connect(self.close)
        for b in (self.bad_btn, self.note_btn, self.overview_btn,
                  self.done_btn):
            left.addWidget(b)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setFixedHeight(int(150 * self._ui_scale))
        self.status.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        left.addWidget(self.status)
        panel = QtWidgets.QWidget()
        panel.setLayout(left)
        panel.setFixedWidth(int(400 * self._ui_scale))
        freeze_heights(left, skip = (self.tone_list,))
        lay.addWidget(panel)
        plots = pg.GraphicsLayoutWidget()
        self.hist_plot = plots.addPlot(row = 0, col = 0)
        self.hist_plot.setLogMode(y = True)
        self.hist_plot.setLabel('bottom', 'Pulse height (kHz/GHz)')
        self.hist_plot.setLabel('left', 'pulses')
        self.hist_curve = pg.PlotCurveItem(np.array([0., 1.]),
                                           np.array([0.5]),
                                           pen = pg.mkPen((100, 100, 250)),
                                           stepMode = 'center')
        self.hist_plot.addItem(self.hist_curve)
        self.fit_curve = self.hist_plot.plot(pen = pg.mkPen('r', width = 2))
        self.win_lines = []
        for _ in range(2):
            line = pg.InfiniteLine(angle = 90,
                                   pen = pg.mkPen((200, 200, 100),
                                                  style = Qt.DashLine))
            self.hist_plot.addItem(line)
            self.win_lines.append(line)
        self.pulse_plot = plots.addPlot(row = 1, col = 0)
        self.pulse_plot.setLogMode(y = True)
        self.pulse_plot.setLabel('bottom', 'Time after the peak (ms)')
        self.pulse_plot.setLabel('left', 'Mean pulse / peak')
        self.pulse_curve = self.pulse_plot.plot(pen = pg.mkPen((100, 100, 250)))
        self.exp_curve = self.pulse_plot.plot(
            pen = pg.mkPen('r', style = Qt.DashLine))
        lay.addWidget(plots, stretch = 1)
        self.setCentralWidget(central)
        add_help(self, 'NEP from photons', [
            ('Keyboard', [
                ('A / D', 'Previous / next tone'),
                ('B', 'Mark the fit bad (or clear the mark), with a reason'),
                ('N (or T)', 'Add a note on the tone'),
                ('O', 'Tone overview: histograms of the NEP, width and rate '
                 'with review limits'),
                ('Ctrl+R', 'Apply the bins and fit width'),
                ('H', 'Show / hide this help')]),
            ('Plots', [
                ('Histogram', 'The single-photon heights with the Gaussian '
                 '(red) fitted within the fit width of the peak; dashed: '
                 'the height window'),
                ('Mean pulse', 'The mean photon pulse after its peak with '
                 'the fitted exponential (red): the decay time in the '
                 'NEP')]),
        ])
        self.resize(int(1200 * self._ui_scale), int(800 * self._ui_scale))

    ############################################################################
    def _list_text(self, i):
        """
        Make a tone's line in the list.

        Parameters:
        i (int): index in ``rows``.

        Returns:
        text (str): the line.
        """
        r_idx = self.res_idxs[i]
        res = self.results.get(self.rows[i])
        mark = 'x' if self.thresholds.is_bad(r_idx) else \
            '*' if r_idx in self.thresholds.reviewed else ' '
        if isinstance(res, dict):
            body = (f"{res['nep_hist_target']:.2g} W/rtHz, "
                    f"{res['sigma_frac'] * 100:.1f}%, {res['n_events']} pulses")
        else:
            body = f'no estimate: {res}'
        own = ' (own fit)' if self.thresholds.has_own(r_idx) else ''
        return f'{mark} res {r_idx}: {body}{own}'

    def _fill_list(self):
        """
        List the tones: all, or those outside the overview limits, with or
        without the bad ones, keeping the selection.
        """
        selected = self.current()
        outside = self.outside_limits() if self._only_outside else None
        listed = []
        for i in range(len(self.rows)):
            if outside is not None and i not in outside and i != selected:
                continue
            if not self._include_bad and i != selected and \
                    self.thresholds.is_bad(self.res_idxs[i]):
                continue
            listed.append(i)
        self.tone_list.blockSignals(True)
        self.tone_list.clear()
        self._list_rows = listed
        for i in listed:
            self.tone_list.addItem(self._list_text(i))
        self.tone_list.blockSignals(False)
        if selected in listed:
            self.tone_list.setCurrentRow(listed.index(selected))
        elif listed:
            self.tone_list.setCurrentRow(0)

    def current(self):
        """
        Return the selected tone.

        Returns:
        i (int): index in ``rows`` (-1 if none).
        """
        li = self.tone_list.currentRow()
        return self._list_rows[li] if 0 <= li < len(self._list_rows) else -1

    def _on_row_changed(self, li):
        """
        Show the tone chosen in the list.

        Parameters:
        li (int): list row.
        """
        if 0 <= li < len(self._list_rows):
            self.select(self._list_rows[li])

    def step_tone(self, step):
        """
        Move to another tone of the list (A and D).

        Parameters:
        step (int): -1 for the previous tone, +1 for the next.
        """
        li = self.tone_list.currentRow() + step
        if 0 <= li < len(self._list_rows):
            self.tone_list.setCurrentRow(li)

    def select_tone(self, i):
        """
        Select a tone, listing it if the list leaves it out.

        Parameters:
        i (int): index in ``rows``.
        """
        if i not in self._list_rows:
            self.set_only_outside(False)
        if i not in self._list_rows:
            self.set_include_bad(True)
        if i in self._list_rows:
            self.tone_list.setCurrentRow(self._list_rows.index(i))

    def set_only_outside(self, only):
        """
        List only the tones outside the overview limits, or all.

        Parameters:
        only (bool): the box.
        """
        self._only_outside = bool(only)
        if self.only_outside.isChecked() != self._only_outside:
            self.only_outside.setChecked(self._only_outside)
        self._fill_list()

    def set_include_bad(self, include):
        """
        List the tones marked bad, or leave them out.

        Parameters:
        include (bool): the box.
        """
        self._include_bad = bool(include)
        if self.include_bad.isChecked() != self._include_bad:
            self.include_bad.setChecked(self._include_bad)
        self._fill_list()

    ############################################################################
    def select(self, i):
        """
        Show tone i: its histogram and fit, mean pulse, and numbers.

        Parameters:
        i (int): index in ``rows``.
        """
        r, r_idx = self.rows[i], self.res_idxs[i]
        self.thresholds.mark_reviewed(r_idx)
        if i in self._list_rows:
            self.tone_list.item(self._list_rows.index(i)).setText(
                self._list_text(i))
        fit = self.thresholds.for_tone(r_idx)
        self.nbins_box.setValue(int(fit['nbins']))
        self.nsig_box.setValue(float(fit['fit_nsigma']))
        res = self.results.get(r)
        c = self.ctx[r]
        self.bad_btn.setText('Clear bad mark (B)' if self.thresholds.is_bad(
            r_idx) else 'Mark fit bad (B)')
        head = ''
        if self.thresholds.is_bad(r_idx):
            head = f"BAD: {self.thresholds.bad[r_idx] or 'no reason given'}\n"
        marks = mark_label(self.root, r_idx, self.stage)
        if marks and not self.thresholds.is_bad(r_idx):
            head += marks + '\n'
        self.win_lines[0].setValue(c['hmin'])
        self.win_lines[1].setValue(c['hmax'])
        if not isinstance(res, dict):
            self.hist_curve.setData(np.array([0., 1.]), np.array([0.5]))
            self.fit_curve.setData([], [])
            self.pulse_curve.setData([], [])
            self.exp_curve.setData([], [])
            self.status.setText(head + f'res {r_idx}: no estimate ({res})')
            return
        x, counts, popt = res['hist']
        edges = np.concatenate(([x[0] - 0.5 * (x[1] - x[0])],
                                0.5 * (x[1:] + x[:-1]),
                                [x[-1] + 0.5 * (x[-1] - x[-2])])) \
            if len(x) > 1 else np.array([x[0] - 0.5, x[0] + 0.5])
        self.hist_curve.setData(edges, np.maximum(counts, 0.5))
        xx = np.linspace(x[0], x[-1], 400)
        self.fit_curve.setData(
            xx, np.maximum(popt[0] * np.exp(-0.5 * ((xx - popt[1]) / popt[2])
                                            ** 2), 0.5))
        if c['avg'] is not None and c['p'] is not None and c['p'] >= 0:
            avg = np.asarray(c['avg'], dtype = float)
            p = int(c['p'])
            y = avg[p:] / avg[p] if avg[p] > 0 else avg[p:]
            t = np.arange(len(y)) * c['dt']
            ok = y > 0
            self.pulse_curve.setData(t[ok] * 1e3, y[ok])
            self.exp_curve.setData(t * 1e3, np.exp(-t / res['tau']))
        else:
            self.pulse_curve.setData([], [])
            self.exp_curve.setData([], [])
        s = self.settings
        self.status.setText(
            head + f"res {r_idx}: {res['n_events']} pulses, "
            f"{c['rate']:.3g}/s, mean photon {res['mu_h']:.3g} kHz/GHz\n"
            f"width / mean {res['sigma_frac'] * 100:.2f}% (filter noise "
            f"{res['noise_frac'] * 100:.2f}%), energy resolution "
            f"{res['sigma_e_mev']:.3g} meV, tau {res['tau'] * 1e6:.3g} us\n"
            f"NEP at {s.wavelength_nm:g} nm: {res['nep_hist']:.3g} W/rtHz "
            f"(filter noise {res['nep_noise']:.3g})\n"
            f"NEP at {s.target_wavelength_um:g} um: "
            f"{res['nep_hist_target']:.3g} W/rtHz (filter noise "
            f"{res['nep_noise_target']:.3g})\n"
            f"pile-up {res['pileup_frac'] * 100:.1f}%; fit {fit['nbins']} "
            f"bins, {fit['fit_nsigma']:g} sigma")

    def apply(self):
        """
        Apply the bins and fit width to the selected tone or to all, and
        fit again (the button, or Ctrl+R).
        """
        i = self.current()
        if i < 0:
            return
        nbins, nsig = int(self.nbins_box.value()), float(self.nsig_box.value())
        if self.scope_tone.isChecked():
            self.thresholds.set_fit(self.res_idxs[i], nbins, nsig)
            rows = [self.rows[i]]
        else:
            self.thresholds.set_fit_all(nbins, nsig)
            rows = list(self.rows)
            self.scope_tone.setChecked(True)
        self.results.update(self.refit(rows, self.thresholds))
        self._fill_list()
        self.select(i)
        self._refresh_overview()

    def keyPressEvent(self, event):
        """
        B marks the fit bad, N adds a note, O opens the overview, A and D
        move through the list.

        Parameters:
        event (QKeyEvent): the key event.
        """
        keys = {Qt.Key_B: self.toggle_bad, Qt.Key_M: self.toggle_bad,
                Qt.Key_N: self.add_note, Qt.Key_T: self.add_note,
                Qt.Key_O: self.open_overview,
                Qt.Key_A: lambda: self.step_tone(-1),
                Qt.Key_D: lambda: self.step_tone(1)}
        if event.key() in keys and not isinstance(
                self.focusWidget(), (QtWidgets.QLineEdit,
                                     QtWidgets.QAbstractSpinBox)):
            keys[event.key()]()
            event.accept()
            return
        super().keyPressEvent(event)

    ############################################################################
    def toggle_bad(self):
        """
        Mark the selected tone's fit bad, asking for a reason, or clear
        its mark (the button, or B); the store's tone marks follow.
        """
        i = self.current()
        if i < 0:
            return
        r_idx = self.res_idxs[i]
        if self.thresholds.is_bad(r_idx):
            self.thresholds.clear_bad(r_idx)
            self._record('clear', '')
        else:
            reason, scope = reason_and_scope(self._ask_reason(), 'local')
            if reason is None:
                return
            self.thresholds.set_bad(r_idx, reason)
            self._record('bad', reason, scope)
        self._fill_list()
        self.select(i)
        self._refresh_overview()

    def add_note(self):
        """
        Record a note on the selected tone (the button, or N).
        """
        i = self.current()
        if i < 0:
            return
        note = self._ask_note()
        if note:
            self._record('note', note)
            self.select(i)

    def _record(self, kind, text, scope = None):
        """
        Write a mark on the selected tone to the registry, if there is
        one.

        Parameters:
        kind (str): 'bad', 'note' or 'clear'.
        text (str): the reason or note.
        scope (str or None): 'global' or 'local'. Default None: local.
        """
        if self.root is None:
            return
        r = self.res_idxs[self.current()]
        if kind == 'clear':
            dl.clear_tone_mark(self.root, r, text, self.stage)
        else:
            dl.add_tone_mark(self.root, r, kind, text, self.stage, scope)

    ############################################################################
    def overview_values(self):
        """
        Return the overview's values per tone.

        Returns:
        values (dict): key (``OVERVIEW``): np.array per tone (NaN
            without an estimate).
        """
        n = len(self.rows)
        out = {k: np.full(n, np.nan) for k, _ in OVERVIEW}
        for i, row in enumerate(self.rows):
            res = self.results.get(row)
            if not isinstance(res, dict):
                continue
            out['nep'][i] = res['nep_hist_target']
            out['sigma_frac'][i] = res['sigma_frac']
            out['rate'][i] = self.ctx[row]['rate']
        return out

    def outside_limits(self, values = None):
        """
        Find the tones outside the overview limits, without an estimate,
        or marked bad.

        Parameters:
        values (dict or None): ``overview_values`` output. Default None:
            computed.

        Returns:
        outside (set of int): indices in ``rows``.
        """
        values = self.overview_values() if values is None else values
        outside = {i for i, r in enumerate(self.res_idxs)
                   if self.thresholds.is_bad(r)}
        for key, _ in OVERVIEW:
            v = values[key]
            lim = self.thresholds.limits.get(key)
            bad = ~np.isfinite(v)
            if lim is not None:
                tol = [1e-9 * max(abs(x), 1e-300) for x in lim]
                bad |= (v < lim[0] - tol[0]) | (v > lim[1] + tol[1])
            outside |= set(np.flatnonzero(bad).tolist())
        return outside

    def open_overview(self):
        """
        Open the tone overview, or bring it to the front (the button, or
        O).
        """
        if self.overview is None:
            self.overview = ToneOverviewWindow(self, items = OVERVIEW)
        self.overview.refresh()
        self.overview.show()
        self.overview.raise_()
        self.overview.activateWindow()

    def _refresh_overview(self):
        """
        Redraw the overview if it is open.
        """
        if self.overview is not None and self.overview.isVisible():
            self.overview.refresh()


def run_nep_histograms(
    ctx, results, fits, refit, settings, title = 'NEP from photons',
    ui_scale = 1.0, root = None, stage = ''
):
    """
    Open the window and wait until it is closed.

    Parameters:
    ctx, results, fits, refit, settings, title, ui_scale, root, stage:
        see ``NepHistogramWindow``.

    Returns:
    fits (HistFits): the fit values and marks.
    results (dict): the results after the review.
    """
    app = get_qapp()
    win = NepHistogramWindow(ctx, results, fits, refit, settings,
                             title = title, ui_scale = ui_scale,
                             root = root, stage = stage)
    delete_on_close(win)
    win.show()
    (getattr(app, 'exec', None) or app.exec_)()
    return win.thresholds, win.results
