"""
Tuning setup window (``3b_tune_gui.py``): the choices made before a
tuning starts. Where to start from (nothing, a tuning of this store, or
a tuning of another store), what to do about the powers (sweep a list,
sweep around the starting powers, or keep them with a constant offset),
whether to apply ``PREDICT`` to the starting tones, what to do about
the frequencies and spans (fq sweep and finder, fq sweep with the
automatic update only, or keep the starting ones), the plan settings
and the new tuning's name. Each step's other settings open in a
parameters window from a button in its box.
"""
import ast
import os
import numpy as np
from pyqtgraph.Qt import QtWidgets
from .. import daq_layout as dl
from ..qt_compat import get_qapp

POWER_MODES = (('sweep', 'Sweep the powers (dBm)'),
               ('around', 'Sweep around the starting powers (offsets, dB)'),
               ('keep', 'Keep the starting powers with a constant offset '
                '(dB)'))
FREQUENCY_MODES = (('finder', 'fq sweep and the fq_finder window'),
                   ('auto', 'fq sweep with the automatic update only'),
                   ('keep', 'Keep the starting frequencies and spans'))
# Parameter groups: where their button goes and what it says
PARAM_GROUPS = (('plan', 'plan', 'Additional parameters...'),
                ('sweeps', 'powers', 'Sweep parameters (both sweeps)...'),
                ('power_fits', 'powers', 'Power fit parameters...'),
                ('predict', 'predict', 'PREDICT parameters...'),
                ('fq_finder', 'frequencies', 'fq_finder parameters...'))

def describe_tuning(tune):
    """
    Describe a tuning in one line, for the start-point list.

    Parameters:
    tune (zarr.Group): the tuning.

    Returns:
    text (str): name, tones, sets, power range and date.
    """
    name = dl.tuning_name(tune)
    if 'tones' not in tune:
        return f'{name} ({tune.basename}): no tones'
    t = dl.load_tones(tune['tones'])
    ares = np.asarray(t['ares'], dtype = float)
    ares = ares[np.isfinite(ares)]
    powers = f'{ares.min():.0f} to {ares.max():.0f} dBm' if len(ares) \
        else 'no powers'
    return (f"{name} ({tune.basename}): {len(t['fres'])} tones in "
            f"{len(np.unique(t['tone_set']))} sets, {powers}, "
            f"{tune.attrs.get('created', '')}")

def steps_text(start, powers, frequencies, predict = False):
    """
    Say which steps a choice runs.

    Parameters:
    start (bool): whether there is a start point.
    powers (str): 'sweep', 'around' or 'keep'.
    frequencies (str): 'finder', 'auto' or 'keep'.
    predict (bool): whether PREDICT is applied to the start. Default
        False.

    Returns:
    text (str): the steps, or why the choice is not possible.
    """
    if not start and (powers != 'sweep' or frequencies == 'keep'):
        return 'Needs a start point'
    steps = ['copy the start' if start else 'plan']
    if start and predict:
        steps.append('PREDICT')
    if powers != 'keep':
        steps += ['power sweep' + (' around the start' if powers == 'around'
                                   else ''), 'power fits']
    if frequencies != 'keep':
        steps += ['fq sweep', 'fq finder' if frequencies == 'finder'
                  else 'automatic frequency update']
    steps.append('tones')
    return 'Steps: ' + ', '.join(steps)

def value_text(value):
    """
    Show a parameter value as the text of its Python literal.

    Parameters:
    value (object): the value (numbers, strings, None, tuples, lists,
        dicts, numpy arrays).

    Returns:
    text (str): the literal.
    """
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    return repr(value)

def parse_value(text):
    """
    Read a parameter value typed as a Python literal.

    Parameters:
    text (str): the literal (numbers, strings, None, True/False, tuples,
        lists, dicts).

    Returns:
    value (object): the value.

    Raises:
    ValueError: if the text is not a literal.
    """
    try:
        return ast.literal_eval(text.strip())
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f'{text.strip()!r} is not a value: give a number, '
                         "a string in quotes, None, True, False, or a "
                         f'tuple, list or dict of those ({exc})') from None

def parse_floats(text, what):
    """
    Read a list of numbers typed with commas or spaces between them.

    Parameters:
    text (str): the numbers.
    what (str): what they are, for the error.

    Returns:
    values (list of float): the numbers.

    Raises:
    ValueError: if a part is not a number.
    """
    try:
        return [float(v) for v in text.replace(',', ' ').split()]
    except ValueError:
        raise ValueError(f'{what}: numbers separated by commas') from None


class ParamsDialog(QtWidgets.QDialog):
    """
    A window to change a step's parameters, typed as Python literals.

    Attributes:
    values (dict): the parameters when accepted, else the ones given.
    """

    def __init__(self, title, values, parent = None):
        """
        Build the window.

        Parameters:
        title (str): window title.
        values (dict): name -> current value.
        parent (QWidget or None): parent. Default None.
        """
        super().__init__(parent)
        self.setWindowTitle(title)
        self.values = dict(values)
        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.edits = {}
        for name, value in values.items():
            edit = QtWidgets.QLineEdit(value_text(value))
            self.edits[name] = edit
            form.addRow(name, edit)
        lay.addLayout(form)
        self.error_label = QtWidgets.QLabel('')
        self.error_label.setWordWrap(True)
        self.error_label.setFixedHeight(40)
        lay.addWidget(self.error_label)
        buttons = QtWidgets.QHBoxLayout()
        self.ok_btn = QtWidgets.QPushButton('OK')
        self.ok_btn.clicked.connect(self.accept)
        self.cancel_btn = QtWidgets.QPushButton('Cancel')
        self.cancel_btn.clicked.connect(self.reject)
        buttons.addStretch(1)
        buttons.addWidget(self.ok_btn)
        buttons.addWidget(self.cancel_btn)
        lay.addLayout(buttons)

    def read(self):
        """
        Read the parameters.

        Returns:
        values (dict): name -> value.

        Raises:
        ValueError: for text that is not a literal.
        """
        out = {}
        for name, edit in self.edits.items():
            try:
                out[name] = parse_value(edit.text())
            except ValueError as exc:
                raise ValueError(f'{name}: {exc}') from None
        return out

    def accept(self):
        """
        Keep the parameters and close (OK); a bad value stays open with
        the reason shown.
        """
        try:
            self.values = self.read()
        except ValueError as exc:
            self.error_label.setText(str(exc))
            return
        super().accept()


class TuneSetupDialog(QtWidgets.QDialog):
    """
    The tuning setup dialog.

    Attributes:
    root (zarr.Group): the store root.
    choices (dict or None): the choices when accepted (``read``).
    params (dict): group -> {name: value} of the step parameters, as
        last set in their windows.
    """

    def __init__(self, root, defaults, parent = None):
        """
        Build the dialog.

        Parameters:
        root (zarr.Group): the store root (its tunings and resonator
            lists).
        defaults (dict): starting values: ``start_store`` (path or
            None), ``start_tuning`` (name or None), ``powers`` (mode),
            ``powers_list`` (list of dBm), ``power_offsets`` (list of
            dB), ``keep_offset`` (dB), ``predict`` (bool),
            ``predict_available`` (bool: PREDICT is set in the script),
            ``frequencies``, ``resonators`` (index or None),
            ``min_sep_lw``, ``n_cal_tones``, ``modules`` (list of int),
            ``name``, ``params`` (group -> {name: value}; see
            ``PARAM_GROUPS``; a missing group has no button).
        parent (QWidget or None): parent. Default None.
        """
        super().__init__(parent)
        self.setWindowTitle('Tuning setup')
        self.root = root
        self.choices = None
        self.params = {k: dict(v) for k, v in
                       (defaults.get('params') or {}).items()}
        self.param_btns = {}
        self._start_store = defaults.get('start_store')
        self._other_tunings = []
        lay = QtWidgets.QVBoxLayout(self)
        # Start point
        box = QtWidgets.QGroupBox('Start from')
        form = QtWidgets.QVBoxLayout(box)
        row = QtWidgets.QHBoxLayout()
        self.start_combo = QtWidgets.QComboBox()
        self.start_combo.addItem('Nothing: plan from a resonator list',
                                 None)
        self.tunings = [root[dl.set_name(k, 'tune')]
                        for k in dl.list_indices(root, 'tune')]
        for t in self.tunings:
            self.start_combo.addItem(describe_tuning(t), t.basename)
        self.start_combo.currentIndexChanged.connect(self._update)
        row.addWidget(self.start_combo, stretch = 1)
        self.browse_btn = QtWidgets.QPushButton('Another store...')
        self.browse_btn.clicked.connect(self.browse)
        row.addWidget(self.browse_btn)
        form.addLayout(row)
        self.start_label = QtWidgets.QLabel('')
        self.start_label.setWordWrap(True)
        self.start_label.setFixedHeight(40)
        form.addWidget(self.start_label)
        lay.addWidget(box)
        # Two columns: powers and PREDICT on the left, frequencies and
        # the plan on the right
        cols = QtWidgets.QHBoxLayout()
        left = QtWidgets.QVBoxLayout()
        right = QtWidgets.QVBoxLayout()
        cols.addLayout(left, stretch = 1)
        cols.addLayout(right, stretch = 1)
        lay.addLayout(cols)
        # Powers: each choice with its text box under it
        box = QtWidgets.QGroupBox('Powers')
        form = QtWidgets.QVBoxLayout(box)
        self.power_radios = {}
        self.power_edits = {}
        texts = dict(
            sweep = ', '.join(f'{v:g}' for v in
                              defaults.get('powers_list') or []),
            around = ', '.join(f'{v:g}' for v in
                               defaults.get('power_offsets') or []),
            keep = f"{float(defaults.get('keep_offset') or 0.):g}")
        holders = dict(sweep = 'e.g. -60, -57, -54, -51',
                       around = 'e.g. -6, -3, 0, 3, 6', keep = '0')
        for key, text in POWER_MODES:
            r = QtWidgets.QRadioButton(text)
            r.toggled.connect(self._update)
            self.power_radios[key] = r
            form.addWidget(r)
            edit = QtWidgets.QLineEdit(texts[key])
            edit.setPlaceholderText(holders[key])
            self.power_edits[key] = edit
            form.addWidget(edit)
        self.offsets_edit = self.power_edits['around']
        self._param_buttons('powers', form)
        left.addWidget(box)
        # PREDICT
        box = QtWidgets.QGroupBox('PREDICT')
        form = QtWidgets.QVBoxLayout(box)
        self.predict_available = bool(defaults.get('predict_available'))
        self.predict_check = QtWidgets.QCheckBox(
            'Apply PREDICT to the starting frequencies, spans and powers'
            if self.predict_available else
            'PREDICT is None in the script: nothing to apply')
        self._predict_wanted = bool(defaults.get('predict', True))
        self._syncing = False
        self.predict_check.toggled.connect(self._on_predict_toggled)
        form.addWidget(self.predict_check)
        self._param_buttons('predict', form)
        left.addWidget(box)
        # Frequencies
        box = QtWidgets.QGroupBox('Frequencies and spans')
        form = QtWidgets.QVBoxLayout(box)
        self.freq_radios = {}
        for key, text in FREQUENCY_MODES:
            r = QtWidgets.QRadioButton(text)
            r.toggled.connect(self._update)
            self.freq_radios[key] = r
            form.addWidget(r)
        self._param_buttons('frequencies', form)
        right.addWidget(box)
        # Plan
        box = QtWidgets.QGroupBox('Plan (without a start point)')
        vbox = QtWidgets.QVBoxLayout(box)
        form = QtWidgets.QFormLayout()
        self.res_combo = QtWidgets.QComboBox()
        for k in dl.list_indices(root, dl.RESONATORS_PREFIX):
            g = root[dl.set_name(k, dl.RESONATORS_PREFIX)]
            n = g['res_idxs_all'].shape[0] if 'res_idxs_all' in g else '?'
            self.res_combo.addItem(f'{g.basename}: {n} resonators', int(k))
        if self.res_combo.count():
            self.res_combo.setCurrentIndex(self.res_combo.count() - 1)
        form.addRow('resonator list', self.res_combo)
        self.sep_box = QtWidgets.QDoubleSpinBox()
        self.sep_box.setRange(0., 1000.)
        self.sep_box.setDecimals(1)
        self.sep_box.setValue(float(defaults.get('min_sep_lw', 5.)))
        form.addRow('MIN_SEP_LW (linewidths)', self.sep_box)
        self.cal_box = QtWidgets.QSpinBox()
        self.cal_box.setRange(0, 1000)
        self.cal_box.setValue(int(defaults.get('n_cal_tones', 0)))
        form.addRow('N_CAL_TONES', self.cal_box)
        self.modules_edit = QtWidgets.QLineEdit(', '.join(
            str(m) for m in defaults.get('modules') or []))
        form.addRow('modules', self.modules_edit)
        self.name_edit = QtWidgets.QLineEdit(str(defaults.get('name') or ''))
        self.name_edit.setPlaceholderText("the new tuning's name")
        form.addRow('name', self.name_edit)
        vbox.addLayout(form)
        self._param_buttons('plan', vbox)
        right.addWidget(box)
        self.steps_label = QtWidgets.QLabel('')
        self.steps_label.setWordWrap(True)
        self.steps_label.setFixedHeight(40)
        left.addStretch(1)
        right.addStretch(1)
        lay.addWidget(self.steps_label)
        buttons = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton('Start')
        self.start_btn.clicked.connect(self.accept)
        self.cancel_btn = QtWidgets.QPushButton('Cancel')
        self.cancel_btn.clicked.connect(self.reject)
        buttons.addStretch(1)
        buttons.addWidget(self.start_btn)
        buttons.addWidget(self.cancel_btn)
        lay.addLayout(buttons)
        # The defaults: the start point first, which the other choices
        # depend on
        if defaults.get('start_tuning') is not None:
            if self._start_store:
                self._add_other_store(self._start_store,
                                      defaults['start_tuning'])
            else:
                src = dl.find_tuning(root, defaults['start_tuning'])
                if src is not None:
                    i = self.start_combo.findData(src.basename)
                    if i >= 0:
                        self.start_combo.setCurrentIndex(i)
        self.power_radios.get(defaults.get('powers', 'sweep'),
                              self.power_radios['sweep']).setChecked(True)
        self.freq_radios.get(defaults.get('frequencies', 'finder'),
                             self.freq_radios['finder']).setChecked(True)
        self._update()

    ############################################################################
    def _on_predict_toggled(self, checked):
        """
        Remember whether the user wants PREDICT (the box is cleared while
        there is no start point) and update.

        Parameters:
        checked (bool): the box's state.
        """
        if not self._syncing:
            self._predict_wanted = bool(checked)
            self._update()

    def _param_buttons(self, where, layout):
        """
        Add the parameter buttons of a box.

        Parameters:
        where (str): the box ('plan', 'powers', 'predict',
            'frequencies').
        layout (QLayout): the box's layout.
        """
        row = QtWidgets.QHBoxLayout()
        for group, box, text in PARAM_GROUPS:
            if box != where or group not in self.params:
                continue
            btn = QtWidgets.QPushButton(text)
            btn.clicked.connect(lambda _=False, g=group: self.edit_params(g))
            self.param_btns[group] = btn
            row.addWidget(btn)
        if row.count():
            row.addStretch(1)
            layout.addLayout(row)

    def edit_params(self, group):
        """
        Open a group's parameters window and keep what it returns.

        Parameters:
        group (str): the group (see ``PARAM_GROUPS``).
        """
        title = dict((g, t.rstrip('.')) for g, _, t in PARAM_GROUPS)[group]
        dlg = ParamsDialog(title, self.params[group], self)
        accepted = dlg.exec() if hasattr(dlg, 'exec') else dlg.exec_()
        if accepted:
            self.params[group] = dlg.values

    def _add_other_store(self, store, tuning = None):
        """
        List another store's tunings in the start list and select one.

        Parameters:
        store (str): the store's path.
        tuning (str or None): the tuning to select (name or index).
            Default None: its latest.
        """
        try:
            other = dl.open_store(store)
        except Exception as exc:
            self.start_label.setText(f'Cannot open {store}: {exc}')
            return
        self._start_store = store
        for t in self._other_tunings:
            i = self.start_combo.findData(t)
            if i >= 0:
                self.start_combo.removeItem(i)
        self._other_tunings = []
        chosen = dl.find_tuning(other, tuning)
        for k in dl.list_indices(other, 'tune'):
            t = other[dl.set_name(k, 'tune')]
            if 'tones' not in t:
                continue
            key = f'{store}::{t.basename}'
            self.start_combo.addItem(
                f'{os.path.basename(store)} {describe_tuning(t)}', key)
            self._other_tunings.append(key)
            if chosen is not None and t.basename == chosen.basename:
                self.start_combo.setCurrentIndex(self.start_combo.count() - 1)
        if not self._other_tunings:
            self.start_label.setText(f'{store} has no tuning with tones')

    def browse(self):
        """
        Choose another store (a folder) whose tunings to start from.
        """
        store = QtWidgets.QFileDialog.getExistingDirectory(
            self, 'Store to start from')
        if store:
            self._add_other_store(store)
            self._update()

    def start_point(self):
        """
        Return the chosen start point.

        Returns:
        store (str or None): another store's path, or None for this one.
        tuning (str or None): the tuning's group name, or None for none.
        """
        data = self.start_combo.currentData()
        if data is None:
            return None, None
        if '::' in str(data):
            store, tuning = str(data).split('::', 1)
            return store, tuning
        return None, str(data)

    def _update(self, *_):
        """
        Enable what the start point allows and say which steps run.
        """
        store, tuning = self.start_point()
        has_start = tuning is not None
        for key in ('around', 'keep'):
            self.power_radios[key].setEnabled(has_start)
        self.freq_radios['keep'].setEnabled(has_start)
        if not has_start:
            if not self.power_radios['sweep'].isChecked():
                self.power_radios['sweep'].setChecked(True)
            if self.freq_radios['keep'].isChecked():
                self.freq_radios['finder'].setChecked(True)
        powers = self.powers()
        for key, edit in self.power_edits.items():
            edit.setEnabled(powers == key)
        can_predict = has_start and self.predict_available
        self.predict_check.setEnabled(can_predict)
        self._syncing = True
        self.predict_check.setChecked(can_predict and self._predict_wanted)
        self._syncing = False
        if 'predict' in self.param_btns:
            self.param_btns['predict'].setEnabled(
                can_predict and self.predict_check.isChecked())
        for w in (self.res_combo, self.sep_box, self.cal_box):
            w.setEnabled(not has_start)
        if 'plan' in self.param_btns:
            self.param_btns['plan'].setEnabled(not has_start)
        text = ''
        if has_start:
            text = 'Start from ' + self.start_combo.currentText()
            if store is None and powers == 'keep' and \
                    self.frequencies() == 'keep':
                text += ' (keeping powers and frequencies of a tuning of '
                'this store is a copy: choose a sweep)'
        self.start_label.setText(text)
        self.steps_label.setText(steps_text(
            has_start, powers, self.frequencies(), self.predict()))

    def powers(self):
        """
        Return the powers choice.

        Returns:
        mode (str): 'sweep', 'around' or 'keep'.
        """
        return next(k for k, r in self.power_radios.items() if r.isChecked())

    def frequencies(self):
        """
        Return the frequencies choice.

        Returns:
        mode (str): 'finder', 'auto' or 'keep'.
        """
        return next(k for k, r in self.freq_radios.items() if r.isChecked())

    def predict(self):
        """
        Return whether PREDICT is applied.

        Returns:
        predict (bool): True if applied.
        """
        return self.predict_available and self.predict_check.isChecked()

    def read(self):
        """
        Read the choices.

        Returns:
        choices (dict): ``start_store``, ``start_tuning``, ``powers``,
            ``powers_list`` (list of float, dBm), ``power_offsets``
            (list of float, dB), ``keep_offset`` (float, dB),
            ``predict`` (bool), ``frequencies``, ``resonators`` (int
            or None), ``min_sep_lw``, ``n_cal_tones``, ``modules``
            (list of int or None), ``name`` (str or None), ``params``
            (group -> {name: value}).

        Raises:
        ValueError: for powers, offsets or modules that do not parse, or
            a copy (keep both from a tuning of this store).
        """
        store, tuning = self.start_point()
        powers, freqs = self.powers(), self.frequencies()
        if tuning is not None and store is None and powers == 'keep' \
                and freqs == 'keep':
            raise ValueError('keeping both the powers and the frequencies '
                             'of a tuning of this store makes a copy: '
                             'choose a sweep')
        powers_list = parse_floats(self.power_edits['sweep'].text(),
                                   'powers') if powers == 'sweep' else []
        if powers == 'sweep' and not powers_list:
            raise ValueError('give the powers to sweep, dBm')
        offsets = parse_floats(self.power_edits['around'].text(),
                               'offsets') if powers == 'around' else []
        if powers == 'around' and not offsets:
            raise ValueError('give the power offsets, dB')
        keep_offset = 0.
        if powers == 'keep':
            values = parse_floats(self.power_edits['keep'].text(), 'offset')
            if len(values) != 1:
                raise ValueError('give one offset for the kept powers, dB')
            keep_offset = values[0]
        try:
            modules = [int(v) for v in self.modules_edit.text().replace(
                ',', ' ').split()] or None
        except ValueError:
            raise ValueError('modules: integers separated by commas') \
                from None
        return dict(start_store = store, start_tuning = tuning,
                    powers = powers, powers_list = powers_list,
                    power_offsets = offsets, keep_offset = keep_offset,
                    predict = self.predict(), frequencies = freqs,
                    resonators = self.res_combo.currentData(),
                    min_sep_lw = float(self.sep_box.value()),
                    n_cal_tones = int(self.cal_box.value()),
                    modules = modules,
                    name = self.name_edit.text().strip() or None,
                    params = {k: dict(v) for k, v in self.params.items()})

    def accept(self):
        """
        Keep the choices and close (Start); a bad value stays open with
        the reason shown.
        """
        try:
            self.choices = self.read()
        except ValueError as exc:
            self.steps_label.setText(str(exc))
            return
        super().accept()


def run_tune_setup(root, defaults):
    """
    Open the tuning setup dialog and wait for Start or Cancel.

    Parameters:
    root (zarr.Group): the store root.
    defaults (dict): see ``TuneSetupDialog``.

    Returns:
    choices (dict or None): ``TuneSetupDialog.read`` output, or None if
        cancelled.
    """
    get_qapp()
    dlg = TuneSetupDialog(root, defaults)
    accepted = dlg.exec() if hasattr(dlg, 'exec') else dlg.exec_()
    return dlg.choices if accepted else None
