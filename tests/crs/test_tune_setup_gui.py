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


def test_dialog_choices(qapp, tmp_path):
    """
    The dialog lists the store's tunings as start points, enables the
    keep and around choices only with one, reads the choices, refuses a
    copy and bad offsets, and takes the defaults.
    """
    root = make_store(tmp_path / 'a.zarr')
    assert 'cold (tune0): 3 tones in 2 sets, -50 to -46 dBm' in \
        tsg.describe_tuning(root['tune0'])
    defaults = dict(powers = 'sweep', power_offsets = [-3., 0., 3.],
                    frequencies = 'finder', min_sep_lw = 4., n_cal_tones = 2,
                    modules = [1], name = 'warm')
    dlg = tsg.TuneSetupDialog(root, defaults)
    assert dlg.start_combo.count() == 2 and dlg.start_point() == (None, None)
    assert not dlg.power_radios['keep'].isEnabled()
    assert not dlg.freq_radios['keep'].isEnabled()
    assert dlg.res_combo.currentData() == 0
    c = dlg.read()
    assert c['start_tuning'] is None and c['powers'] == 'sweep'
    assert c['frequencies'] == 'finder' and c['power_offsets'] == []
    assert c['min_sep_lw'] == 4. and c['n_cal_tones'] == 2
    assert c['modules'] == [1] and c['name'] == 'warm'
    assert 'Steps: plan' in dlg.steps_label.text()
    # A start point
    dlg.start_combo.setCurrentIndex(1)
    assert dlg.start_point() == (None, 'tune0')
    assert dlg.power_radios['keep'].isEnabled() and \
        dlg.freq_radios['keep'].isEnabled() and not dlg.res_combo.isEnabled()
    dlg.power_radios['around'].setChecked(True)
    assert dlg.offsets_edit.isEnabled()
    dlg.offsets_edit.setText('-6, -3, 0')
    dlg.freq_radios['keep'].setChecked(True)
    c = dlg.read()
    assert c['start_tuning'] == 'tune0' and c['start_store'] is None
    assert c['powers'] == 'around' and c['power_offsets'] == [-6., -3., 0.]
    assert c['frequencies'] == 'keep'
    assert 'around the start' in dlg.steps_label.text()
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
    dlg.start_combo.setCurrentIndex(0)
    assert dlg.powers() == 'sweep' and dlg.frequencies() == 'finder'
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
    dlg.close()
    # Defaults that name a start point select it
    dlg2 = tsg.TuneSetupDialog(root, dict(defaults, start_tuning = 'cold',
                                          powers = 'keep'))
    assert dlg2.start_point() == (None, 'tune0') and dlg2.powers() == 'keep'
    dlg2.close()
