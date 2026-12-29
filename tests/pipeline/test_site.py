"""
Tests of citkid.pipeline.site helpers (the whole site is built in
tests/procedures/test_scripts.py).
"""
import pytest
from citkid import daq_layout as dl
from citkid.pipeline import site


def test_store_suffix(tmp_path):
    """
    The suffix follows the device name; when the file name does not
    start with the device, it is what follows the last underscore.
    """
    root = dl.create_store(tmp_path / 'devA_screen.zarr', 'devA', 'cd')
    assert site.store_suffix(root) == ('devA_screen', 'screen')
    root = dl.create_store(tmp_path / 'L261022p1-die3_screen.zarr',
                           'L261002p1-die3', 'cd')
    assert site.store_suffix(root) == ('L261022p1-die3_screen', 'screen')
    root = dl.create_store(tmp_path / 'devB.zarr', 'devB', 'cd')
    assert site.store_suffix(root) == ('devB', '')


@pytest.mark.parametrize('schedule, text', [
    (None, ''),
    (dict(fmin_mhz = None), ''),
    (dict(fmin_mhz = 314.02, fmax_mhz = 2421.2, n = 938, outliers_mhz = [],
          modules = [4], bank = 'low', ncos_mhz = [666.77, 817.73]),
     '314 to 2421 MHz'),
    (dict(fmin_mhz = 500., fmax_mhz = 900.4, n = 12,
          outliers_mhz = [120., 2900.1, 3000.],
          modules = [1, 2], bank = None, ncos_mhz = []),
     '500 to 900 MHz, 1 below, 2 above'),
])
def test_schedule_text(schedule, text):
    """
    The schedule cell names the range and counts the outliers on
    each side.
    """
    assert site.schedule_text(schedule) == text


def test_frequency_schedule(tmp_path):
    """
    The schedule comes from the latest tuning's resonator list and its
    CRS configuration; an outlying resonance is listed apart.
    """
    import numpy as np
    root = dl.create_store(tmp_path / 'devA_screen.zarr', 'devA', 'cd')
    fres = list(np.linspace(1e9, 1.2e9, 20)) + [3.5e9]
    dl.save_resonators(root, 0, fres, 2e4, 'x')
    tune, _ = dl.new_tuning(root, 0)
    dl.write_tune_config(tune, dict(
        modules = [3], analog_bank_high = True, tone_sets = [{'3': 1.1e9}]))
    inv = site.inventory(root)
    sched = site.frequency_schedule(root, inv)
    assert sched['n'] == 21 and sched['outliers_mhz'] == [3500.]
    assert sched['fmin_mhz'] == pytest.approx(1000.)
    assert sched['fmax_mhz'] == pytest.approx(1200.)
    assert sched['modules'] == [3] and sched['bank'] == 'high'
    assert sched['ncos_mhz'] == [1100.]
    assert site.schedule_text(sched) == '1000 to 1200 MHz, 1 above'
    assert site.frequency_schedule(
        dl.create_store(tmp_path / 'b.zarr', 'b', 'cd'), {}) is None


def test_comments(tmp_path):
    """
    Comments are read from the device folder's comments.json, summed up
    for the top page, rendered on the device page, and kept when the
    folder is cleared for an overwrite.
    """
    import json
    dev = tmp_path / 'cd' / 'dev'
    dev.mkdir(parents = True)
    assert site.load_comments(str(dev)) == []
    assert site.comments_summary([]) == ''
    assert 'No comments yet' in site.comments_html([])
    (dev / 'comments.json').write_text(json.dumps([
        dict(who = 'AB', when = '2026-11-23 10:00:00', text = 'looks\nfine'),
        dict(who = '', when = '2026-11-23 11:00:00',
             text = 'x' * 100 + ' <b>')]), 'utf-8')
    comments = site.load_comments(str(dev))
    assert [c['who'] for c in comments] == ['AB', '']
    assert comments[0]['id'] == '' and comments[0]['edited'] == ''
    text = site.comments_summary(comments)
    assert text.startswith('2; latest 2026-11-23 11:00:00: xxx')
    assert text.endswith('...') and len(text) < 120
    html = site.comments_html(comments)
    assert 'looks<br>fine' in html and '&lt;b&gt;' in html
    edited = site.comments_html([dict(id = 'c1', who = 'AB',
                                      when = '2026-11-23 10:00:00',
                                      text = 'x', edited = '2026-11-23 '
                                      '12:00:00')])
    assert '(edited 2026-11-23 12:00:00)' in edited
    for word in ('add', 'edit', 'delete', 'uniqid', 'array_splice',
                 'LOCK_EX'):
        assert word in site.COMMENTS_PHP_SOURCE
    for word in ('data-edit', 'data-delete', 'Save edit', 'confirm('):
        assert word in site.COMMENTS_SCRIPT
    (dev / 'index.html').write_text('x')
    (dev / 'figures').mkdir()
    (dev / 'figures' / 'a.png').write_bytes(b'0')
    site.clear_device_dir(str(dev))
    assert sorted(p.name for p in dev.iterdir()) == ['comments.json']
    (dev / 'comments.json').write_text('not json', 'utf-8')
    assert site.load_comments(str(dev)) == []
    row = site.index_row(dict(device = 'dev'), 'cd', 'dev', comments)
    assert row['Comments'] == text and list(row) == site.INDEX_COLUMNS


def test_setup_note():
    """
    An item's readout chain is noted only where it differs from the
    store's, unset values included.
    """
    from citkid import daq_layout as dl
    base = dict(fridge_ch = '3', dac_attenuation = '20 dB', warm_amps = '')
    assert site.setup_note(None, base) == ''
    assert site.setup_note(dict(base), base) == ''
    assert site.setup_note(dict(base, dac_attenuation = '30 dB'), base) \
        == '; setup: dac_attenuation 30 dB'
    text = site.setup_note(dict(fridge_ch = '3', warm_amps = 'LNF x2'), base)
    assert 'warm_amps LNF x2' in text and 'dac_attenuation (unset)' in text
    assert dl.setup_text(base) == 'fridge_ch 3, dac_attenuation 20 dB'
    assert dl.setup_text(None) == ''


def test_warning_and_rate_flag_html():
    """
    A warning is a red box; the rate flag names the results and what it
    is about, without advice on what to take.
    """
    from citkid.pipeline import site
    assert site.warning_html('') == '' and site.warning_html(None) == ''
    assert site.warning_html(' <b>x</b> ') == \
        '<p class="warn">&lt;b&gt;x&lt;/b&gt;</p>'
    # line breaks written in the store browser are kept on the page
    assert site.warning_html('first\nsecond') == \
        '<p class="warn">first\nsecond</p>'
    warn_css = site.CSS[site.CSS.index('.warn {'):]
    assert 'white-space: pre-line' in warn_css[:warn_css.index('}')]
    items = [dict(name = 'a', rate_flag = True, rate_median = 3.2),
             dict(name = 'b', rate_flag = False, rate_median = 0.5)]
    html = site.rate_flag_html(items)
    assert 'a (3.2 /s)' in html and 'b (' not in html
    assert 'not the small-signal lifetime.</p>' in html
    assert 'Take a run' not in html
    nep = site.rate_flag_html(items, 'nep')
    assert 'not the small-signal NEP.</p>' in nep
    assert site.rate_flag_html(items[1:]) == ''


def test_calibration_warnings_for_5a_and_compression():
    """Every 5a calibration warns, and so does one marked compressed; a
    plain pole-inversion one does not; the device page warns only when a
    reported calibration was compressed (a 5a one is warned about in the
    sections made from it)."""
    from citkid.pipeline import site
    assert site.calibration_warning(dict(method = 'pole')) == ''
    w = site.calibration_warning(dict(method = 'theta'))
    assert w == site.CAL_5A_WARNING
    assert site.calibration_warning({}) == w  # old groups: no attribute
    assert site.calibration_warning(dict(method = 'pole', compressed = True)) \
        == site.CAL_COMPRESSED_WARNING
    wc = site.calibration_warning(dict(method = 'theta', compressed = True))
    assert wc.startswith(site.CAL_COMPRESSED_WARNING) and w in wc
    dev = site.device_calibration_warning
    inv = dict(calibrations = [dict(method = 'pole')])
    assert dev(inv) == ''
    inv['calibrations'].append(dict(method = 'theta', in_report = False))
    assert dev(inv) == ''
    inv['calibrations'].append(dict(method = 'pole', compressed = True))
    assert 'compressed readout:' in dev(inv) and '5a' not in dev(inv)
    inv['calibrations'].append(dict(method = 'theta'))
    assert '5a' not in dev(inv)
    assert dev(dict(calibrations = [{}])) == ''
    # A result names the calibrations it was made from that warn
    inv = dict(calibrations = [dict(path = 'ts_cal0', method = 'pole'),
                               dict(path = 'ts_cal1', method = 'theta')])
    used = site.used_calibration_warning
    assert used(inv, ['ts_cal0', None]) == ''
    assert used(inv, ['ts_cal1/set0', 'ts_cal1', 'ts_cal0']) == \
        'Made from ts_cal1: ' + w


def test_readout_tables(tmp_path):
    """
    A measurement's readout is its setup plus the CRS and modules; the
    first measurement's is a table, a later one's a table of
    differences, nothing when alike.
    """
    import numpy as np
    from citkid import daq_layout as dl
    from citkid.pipeline import site
    root = dl.create_store(tmp_path / 's.zarr', 'd', 'c', setup = dict(
        fridge_ch = '3', temperature = '125 mK'))
    root.attrs['crs_serial_number'] = 45
    vna = dl.create_group(root, 'vna0', 'raw')
    vna.attrs['setup'] = dict(fridge_ch = '3', temperature = '125 mK')
    dl.write_array(vna, 'chunk_modules', np.array([2, 2, 3]))
    cal = dl.create_group(root, 'cal0', 'raw')
    cal.attrs.update(dict(serial_number = 46, full_scale_dbm_module2 = 7.,
                          pass_ncos = [{'4': 5e8}]))
    first = site.readout_of(root, vna.attrs['setup'], [vna])
    assert first['fridge_ch'] == '3' and first['crs'] == '45'
    assert first['modules'] == '2, 3' and first['dac_filters'] == ''
    second = site.readout_of(root, dict(fridge_ch = '3', temperature = '',
                                        warm_amps = 'LNF'), [cal])
    assert second['crs'] == '46' and second['modules'] == '2, 4'
    html = site.readout_table_html(first, 'Setup of the first measurement')
    assert 'class="readout"' in html and '<th>modules</th><td>2, 3</td>' \
        in html and 'dac_filters' not in html
    diff = site.readout_diff(second, first)
    assert ('temperature', '', '125 mK') in diff
    assert ('warm_amps', 'LNF', '') in diff and ('crs', '46', '45') in diff
    assert all(k != 'fridge_ch' for k, _, _ in diff)
    html = site.readout_diff_html(second, first)
    assert 'first measurement' in html and '(unset)' in html
    assert site.readout_diff_html(dict(first), first) == ''
    assert site.readout_diff(None, first) == []
    note = site.setup_note(second, first)
    assert 'crs 46' in note and 'temperature (unset)' in note
