"""
Tests of the tuning setup window (citkid.crs.tune_setup_gui).
"""
import numpy as np
import pytest
from citkid import daq_layout as dl
from citkid.crs import tune_setup_gui as tsg
from citkid.qt_compat import get_qapp


@pytest.fixture
def qapp():
    """
    Return the QApplication.

    Returns:
    app (QApplication): the application.
    """
    return get_qapp()


def make_store(path, with_tuning = True):
    """
    Make a store with a resonator list and, if asked, a tuning with
    tones.

    Parameters:
    path (Path): the store.
    with_tuning (bool): If True (default), add tune0 with 3 tones.

    Returns:
    root (zarr.Group): the store root.
    """
    root = dl.create_store(path, 'devA', 'cd1')
    dl.save_resonators(root, 0, [1e9, 1.1e9, 1.2e9], 2e4, 'x')
    if with_tuning:
        tune, _ = dl.new_tuning(root, 0, name = 'cold')
        dl.save_tones(dl.create_group(tune, 'tones', 'decision'),
                      [1e9, 1.1e9, 1.2e9], 3e4, [-50., -48., -46.],
                      [0, 1, 2], tone_set = [0, 0, 1], tone_module = [1, 1, 1])
        dl.write_tune_config(tune, dict(tone_sets = [{'1': 1.05e9},
                                                     {'1': 1.2e9}], bw = 5e8))
    return root


def test_steps_text():
    assert tsg.steps_text(False, 'sweep', 'finder').startswith('Steps: plan')
    assert tsg.steps_text(False, 'keep', 'finder') == 'Needs a start point'
    assert tsg.steps_text(True, 'keep', 'auto') == \
        'Steps: copy the start, fq sweep, automatic frequency update, tones'
    assert 'around the start' in tsg.steps_text(True, 'around', 'keep')
    assert tsg.steps_text(True, 'keep', 'auto', predict = True).startswith(
        'Steps: copy the start, PREDICT, fq sweep')
    assert 'PREDICT' not in tsg.steps_text(False, 'sweep', 'auto', True)


def test_values():
    assert tsg.value_text(np.array([1., 2.])) == '[1.0, 2.0]'
    assert tsg.value_text(np.float64(0.5)) == '0.5'
    assert tsg.value_text((0.05, 0.8)) == '(0.05, 0.8)'
    assert tsg.parse_value("'spacing'") == 'spacing'
    assert tsg.parse_value(' None ') is None
    assert tsg.parse_value('(1, 2)') == (1, 2)
    with pytest.raises(ValueError, match = 'not a value'):
        tsg.parse_value('spacing')
    assert tsg.parse_floats('-6, -3 0', 'x') == [-6., -3., 0.]
    with pytest.raises(ValueError, match = 'commas'):
        tsg.parse_floats('a', 'offsets')


def test_params_dialog(qapp):
    """
    The parameters window shows the values as literals, reads them
    back, and keeps the given values when a value does not parse.
    """
    dlg = tsg.ParamsDialog('Plan', dict(PAIRS = 'drop_both', FMIN = None,
                                        WINDOWS = np.array([1, 2])))
    assert dlg.edits['PAIRS'].text() == "'drop_both'"
    assert dlg.edits['WINDOWS'].text() == '[1, 2]'
    dlg.edits['FMIN'].setText('300e6')
    dlg.edits['PAIRS'].setText('keep_stronger')
    dlg.accept()
    assert dlg.values['FMIN'] is None and 'PAIRS' in dlg.error_label.text()
    dlg.edits['PAIRS'].setText("'keep_stronger'")
    dlg.accept()
    assert dlg.values == dict(PAIRS = 'keep_stronger', FMIN = 300e6,
                              WINDOWS = [1, 2])
    dlg.close()


def test_dialog_choices(qapp, tmp_path):
    """
    The dialog lists the store's tunings as start points, enables the
    keep and around choices only with one, reads the choices, refuses a
    copy and bad offsets, and takes the defaults.
    """
    root = make_store(tmp_path / 'a.zarr')
    assert 'cold (tune0): 3 tones in 2 sets, -50 to -46 dBm' in \
        tsg.describe_tuning(root['tune0'])
    params = dict(plan = dict(PAIRS = 'drop_both', FMIN = None),
                  sweeps = dict(NSAMPS = 200), power_fits = dict(ANL = 0.5),
                  predict = dict(shift_hz = 0.),
                  fq_finder = dict(FRES_UPDATE_METHOD = 'spacing'))
    defaults = dict(powers = 'sweep', powers_list = [-60., -57.],
                    power_offsets = [-3., 0., 3.], keep_offset = 0.,
                    predict_available = True, frequencies = 'finder',
                    min_sep_lw = 4., n_cal_tones = 2, modules = [1],
                    name = 'warm', params = params)
    dlg = tsg.TuneSetupDialog(root, defaults)
    assert dlg.start_combo.count() == 2 and dlg.start_point() == (None, None)
    assert not dlg.power_radios['keep'].isEnabled()
    assert not dlg.freq_radios['keep'].isEnabled()
    assert dlg.res_combo.currentData() == 0
    assert dlg.power_edits['sweep'].text() == '-60, -57'
    assert dlg.power_edits['sweep'].isEnabled()
    assert not dlg.power_edits['around'].isEnabled()
    assert dlg.power_edits['keep'].text() == '0'
    # PREDICT needs a start point
    assert not dlg.predict_check.isEnabled() and not dlg.predict()
    assert not dlg.param_btns['predict'].isEnabled()
    assert dlg.param_btns['plan'].isEnabled()
    assert set(dlg.param_btns) == set(params)
    c = dlg.read()
    assert c['start_tuning'] is None and c['powers'] == 'sweep'
    assert c['powers_list'] == [-60., -57.] and c['keep_offset'] == 0.
    assert c['frequencies'] == 'finder' and c['power_offsets'] == []
    assert c['min_sep_lw'] == 4. and c['n_cal_tones'] == 2
    assert c['modules'] == [1] and c['name'] == 'warm'
    assert c['params'] == params and c['predict'] is False
    assert 'Steps: plan' in dlg.steps_label.text()
    dlg.power_edits['sweep'].setText('')
    with pytest.raises(ValueError, match = 'powers to sweep'):
        dlg.read()
    dlg.power_edits['sweep'].setText('-50, -45')
    assert dlg.read()['powers_list'] == [-50., -45.]
    # A start point
    dlg.start_combo.setCurrentIndex(1)
    assert dlg.start_point() == (None, 'tune0')
    assert dlg.power_radios['keep'].isEnabled() and \
        dlg.freq_radios['keep'].isEnabled() and not dlg.res_combo.isEnabled()
    dlg.power_radios['around'].setChecked(True)
    assert dlg.offsets_edit.isEnabled()
    assert not dlg.power_edits['sweep'].isEnabled()
    dlg.offsets_edit.setText('-6, -3, 0')
    dlg.freq_radios['keep'].setChecked(True)
    c = dlg.read()
    assert c['start_tuning'] == 'tune0' and c['start_store'] is None
    assert c['powers'] == 'around' and c['power_offsets'] == [-6., -3., 0.]
    assert c['frequencies'] == 'keep' and c['powers_list'] == []
    assert 'around the start' in dlg.steps_label.text()
    # PREDICT with a start point, with its parameters
    assert dlg.predict_check.isEnabled() and dlg.predict()
    assert dlg.param_btns['predict'].isEnabled()
    assert not dlg.param_btns['plan'].isEnabled()
    assert 'PREDICT' in dlg.steps_label.text()
    dlg.params['predict'] = dict(shift_hz = 1e3)
    assert dlg.read()['params']['predict'] == dict(shift_hz = 1e3)
    dlg.predict_check.setChecked(False)
    assert not dlg.read()['predict'] and \
        not dlg.param_btns['predict'].isEnabled()
    assert 'PREDICT' not in dlg.steps_label.text()
    # Kept powers with an offset
    dlg.power_radios['keep'].setChecked(True)
    dlg.freq_radios['finder'].setChecked(True)
    assert dlg.power_edits['keep'].isEnabled()
    dlg.power_edits['keep'].setText('3')
    assert dlg.read()['keep_offset'] == 3.
    dlg.power_edits['keep'].setText('1, 2')
    with pytest.raises(ValueError, match = 'one offset'):
        dlg.read()
    dlg.power_edits['keep'].setText('-2')
    dlg.freq_radios['keep'].setChecked(True)
    # A copy is refused; empty offsets too
    dlg.power_radios['keep'].setChecked(True)
    with pytest.raises(ValueError, match = 'copy'):
        dlg.read()
    dlg.accept()
    assert dlg.choices is None and 'copy' in dlg.steps_label.text()
    dlg.freq_radios['finder'].setChecked(True)
    dlg.power_radios['around'].setChecked(True)
    dlg.offsets_edit.setText('')
    with pytest.raises(ValueError, match = 'offsets'):
        dlg.read()
    dlg.offsets_edit.setText('3')
    dlg.accept()
    assert dlg.choices['power_offsets'] == [3.]
    # Back to no start point: the choices that need one fall back
    dlg.predict_check.setChecked(True)
    dlg.start_combo.setCurrentIndex(0)
    assert dlg.powers() == 'sweep' and dlg.frequencies() == 'finder'
    assert not dlg.predict() and not dlg.predict_check.isChecked()
    # Another store's tuning
    other = tmp_path / 'b.zarr'
    make_store(other)
    dlg._add_other_store(str(other), 'cold')
    store, tuning = dlg.start_point()
    assert store == str(other) and tuning == 'tune0'
    dlg.power_radios['keep'].setChecked(True)
    dlg.freq_radios['keep'].setChecked(True)
    c = dlg.read()
    assert c['start_store'] == str(other) and c['powers'] == 'keep'
    assert c['keep_offset'] == -2.
    dlg.close()
    # Defaults that name a start point select it; PREDICT on by default
    # when the script sets it, off when asked
    dlg2 = tsg.TuneSetupDialog(root, dict(defaults, start_tuning = 'cold',
                                          powers = 'keep', keep_offset = 1.5))
    assert dlg2.start_point() == (None, 'tune0') and dlg2.powers() == 'keep'
    assert dlg2.power_edits['keep'].text() == '1.5' and dlg2.predict()
    dlg2.close()
    dlg3 = tsg.TuneSetupDialog(root, dict(defaults, start_tuning = 'cold',
                                          predict = False))
    assert not dlg3.predict() and dlg3.predict_check.isEnabled()
    dlg3.close()
    # Without PREDICT in the script the box cannot be ticked
    dlg4 = tsg.TuneSetupDialog(root, dict(defaults, start_tuning = 'cold',
                                          predict_available = False,
                                          params = dict(plan = {})))
    assert not dlg4.predict_check.isEnabled() and not dlg4.predict()
    assert 'None' in dlg4.predict_check.text()
    assert set(dlg4.param_btns) == {'plan'}
    dlg4.close()
