"""
Tuning setup window (``3_tune_gui.py``): three independent choices
before a tuning starts. Where to start from (nothing, a tuning of this
store, or a tuning of another store), what to do about the powers
(sweep them, sweep around the start's, or keep the start's) and about
the frequencies and spans (fq sweep and finder, fq sweep with the
automatic update only, or keep the start's), plus the plan settings
and the new tuning's name.
"""
import os
import numpy as np
from pyqtgraph.Qt import QtWidgets
from .. import daq_layout as dl
from ..qt_compat import get_qapp

POWER_MODES = (('sweep', 'Sweep the powers (POWERS)'),
               ('around', 'Sweep around the start\'s powers (offsets, dB)'),
               ('keep', 'Keep the start\'s powers'))
FREQUENCY_MODES = (('finder', 'fq sweep and the fq_finder window'),
                   ('auto', 'fq sweep with the automatic update only'),
                   ('keep', 'Keep the start\'s frequencies and spans'))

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

def steps_text(start, powers, frequencies):
    """
    Say which steps a choice runs.

    Parameters:
    start (bool): whether there is a start point.
    powers (str): 'sweep', 'around' or 'keep'.
    frequencies (str): 'finder', 'auto' or 'keep'.

    Returns:
    text (str): the steps, or why the choice is not possible.
    """
    if not start and (powers != 'sweep' or frequencies == 'keep'):
        return 'Needs a start point'
    steps = ['copy the start' if start else 'plan']
    if powers != 'keep':
        steps += ['power sweep' + (' around the start' if powers == 'around'
                                   else ''), 'power fits']
    if frequencies != 'keep':
        steps += ['fq sweep', 'fq finder' if frequencies == 'finder'
                  else 'automatic frequency update']
    steps.append('tones')
    return 'Steps: ' + ', '.join(steps)


class TuneSetupDialog(QtWidgets.QDialog):
    """
    The tuning setup dialog.

    Attributes:
    root (zarr.Group): the store root.
    choices (dict or None): the choices when accepted (``read``).
    """

    def __init__(self, root, defaults, parent = None):
        """
        Build the dialog.

        Parameters:
        root (zarr.Group): the store root (its tunings and resonator
            lists).
        defaults (dict): starting values: ``start_store`` (path or
            None), ``start_tuning`` (name or None), ``powers``,
            ``power_offsets`` (list of dB), ``frequencies``,
            ``resonators`` (index or None), ``min_sep_lw``,
            ``n_cal_tones``, ``modules`` (list of int), ``name``.
        parent (QWidget or None): parent. Default None.
        """
        super().__init__(parent)
        self.setWindowTitle('Tuning setup')
        self.root = root
        self.choices = None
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
        # Powers
        box = QtWidgets.QGroupBox('Powers')
        form = QtWidgets.QVBoxLayout(box)
        self.power_radios = {}
        for key, text in POWER_MODES:
            r = QtWidgets.QRadioButton(text)
            r.toggled.connect(self._update)
            self.power_radios[key] = r
            form.addWidget(r)
        self.offsets_edit = QtWidgets.QLineEdit(', '.join(
            f'{v:g}' for v in defaults.get('power_offsets', [])))
        self.offsets_edit.setPlaceholderText('e.g. -6, -3, 0, 3, 6')
        form.addWidget(self.offsets_edit)
        lay.addWidget(box)
        # Frequencies
        box = QtWidgets.QGroupBox('Frequencies and spans')
        form = QtWidgets.QVBoxLayout(box)
        self.freq_radios = {}
        for key, text in FREQUENCY_MODES:
            r = QtWidgets.QRadioButton(text)
            r.toggled.connect(self._update)
            self.freq_radios[key] = r
            form.addWidget(r)
        lay.addWidget(box)
        # Plan
        box = QtWidgets.QGroupBox('Plan (without a start point)')
        form = QtWidgets.QFormLayout(box)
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
        lay.addWidget(box)
        self.steps_label = QtWidgets.QLabel('')
        self.steps_label.setWordWrap(True)
        self.steps_label.setFixedHeight(40)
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
        self.offsets_edit.setEnabled(powers == 'around')
        for w in (self.res_combo, self.sep_box, self.cal_box):
            w.setEnabled(not has_start)
        text = ''
        if has_start:
            text = 'Start from ' + self.start_combo.currentText()
            if store is None and powers == 'keep' and \
                    self.frequencies() == 'keep':
                text += ' (keeping powers and frequencies of a tuning of '
                'this store is a copy: choose a sweep)'
        self.start_label.setText(text)
        self.steps_label.setText(steps_text(has_start, powers,
                                            self.frequencies()))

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

    def read(self):
        """
        Read the choices.

        Returns:
        choices (dict): ``start_store``, ``start_tuning``, ``powers``,
            ``power_offsets`` (list of float), ``frequencies``,
            ``resonators`` (int or None), ``min_sep_lw``,
            ``n_cal_tones``, ``modules`` (list of int or None), ``name``
            (str or None).

        Raises:
        ValueError: for offsets or modules that do not parse, or a copy
            (keep both from a tuning of this store).
        """
        store, tuning = self.start_point()
        powers, freqs = self.powers(), self.frequencies()
        if tuning is not None and store is None and powers == 'keep' \
                and freqs == 'keep':
            raise ValueError('keeping both the powers and the frequencies '
                             'of a tuning of this store makes a copy: '
                             'choose a sweep')
        offsets = [float(v) for v in self.offsets_edit.text().replace(
            ',', ' ').split()] if powers == 'around' else []
        if powers == 'around' and not offsets:
            raise ValueError('give the power offsets, dB')
        modules = [int(v) for v in self.modules_edit.text().replace(
            ',', ' ').split()] or None
        return dict(start_store = store, start_tuning = tuning,
                    powers = powers, power_offsets = offsets,
                    frequencies = freqs,
                    resonators = self.res_combo.currentData(),
                    min_sep_lw = float(self.sep_box.value()),
                    n_cal_tones = int(self.cal_box.value()),
                    modules = modules,
                    name = self.name_edit.text().strip() or None)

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
