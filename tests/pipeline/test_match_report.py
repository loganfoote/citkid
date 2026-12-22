"""
Tests of citkid.pipeline.match_report (the report of a resonance match,
res_match{m}) and its section of the report site.
"""
import os
import numpy as np
import pytest
from citkid import daq_layout as dl
from citkid.pipeline import match_report as mr
from citkid.pipeline import site

F_OTHER = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5]) * 1e9
# This sweep: the first four shifted down by 1e-3 (one to one), two
# resonances where the other has one (2:1), and one of its own
F_THIS = np.concatenate((F_OTHER[:4] * (1 - 1e-3), [1.499e9, 1.4995e9],
                         [1.6e9]))
GIDS_THIS = np.array([0, 1, 2, 3, 5, 5, 6])
GIDS_OTHER = np.array([0, 1, 2, 3, 4, 5])


def make_sweep(root, fr, Qi, Qc, valid_Qi = None):
    """
    Save a VNA sweep's full sweep fit (rows in reverse frequency order,
    as a fit may leave them) and the resonator list made from it.

    Parameters:
    root (zarr.Group): the store root.
    fr, Qi, Qc (np.array): per resonance, in frequency order.
    valid_Qi (np.array or None): Qi validity. Default None: all valid.
    """
    n = len(fr)
    valid_Qi = np.ones(n, bool) if valid_Qi is None else valid_Qi
    g = dl.create_group(root, 'vna0', 'raw')
    fit = g.create_group('full_sweep_fit')
    rev = slice(None, None, -1)
    for name, v in (('fr', fr), ('fres_input', fr + 50.),
                    ('fr_err', np.full(n, 10.)), ('Qi', Qi),
                    ('Qi_err', Qi * 0.01), ('Qc', Qc),
                    ('Qc_err', Qc * 0.01),
                    ('valid_fr', np.ones(n, bool)), ('valid_Qi', valid_Qi),
                    ('valid_Qc', np.ones(n, bool)),
                    ('valid_phi', np.ones(n, bool)),
                    ('Qr', 1 / (1 / Qi + 1 / Qc)), ('Qr_err', np.ones(n)),
                    ('amp', np.ones(n)), ('amp_err', np.ones(n)),
                    ('phi', np.zeros(n)), ('phi_err', np.ones(n)),
                    ('snr', np.full(n, 100.))):
        fit.create_array(name, data = np.asarray(v)[rev])
    for name in ('fit_status', 'flags'):
        fit.create_array(name, data = np.array(
            ['ok' if name == 'fit_status' else ''] * n))
    dl.save_resonators(root, 0, fr, 4e3, 'vna0/full_sweep_fit')


def make_match(root, other_store, other_cooldown):
    """
    Save a match of this store's vna0 to the other's.

    Parameters:
    root (zarr.Group): this store's root.
    other_store (str): the other store's path as saved.
    other_cooldown (str): its cooldown.

    Returns:
    grp (zarr.Group): ``res_match0``.
    """
    g = dl.create_group(root, 'res_match0', 'decision', attrs = dict(
        sweep = 'vna0', resonators = 'resonators0',
        other_store = other_store, other_device = 'devA',
        other_cooldown = other_cooldown, other_sweep = 0,
        notes = 'warm-up between'))
    for name, v in (('fres1', F_THIS), ('res_idx1', np.arange(len(F_THIS))),
                    ('group_ids1', GIDS_THIS), ('fres2', F_OTHER),
                    ('res_idx2', np.arange(len(F_OTHER))),
                    ('group_ids2', GIDS_OTHER),
                    ('ambiguous_groups', np.array([5])),
                    ('res_matcher_ds2_f_offset', np.array([-1e6]))):
        g.create_array(name, data = v)
    return g


@pytest.fixture
def stores(tmp_path):
    """
    Two stores of one device in two cooldowns' folders (cd0: the other,
    cd1: this one, with the match).

    Returns:
    root (zarr.Group): this store's root.
    other_path (str): the other store's path.
    """
    other_path = str(tmp_path / 'cd0' / 'devA.zarr')
    other = dl.create_store(other_path, 'devA', 'cd0')
    n = len(F_OTHER)
    valid = np.ones(n, bool)
    valid[2] = False
    make_sweep(other, F_OTHER, np.full(n, 1e5), np.full(n, 4e4), valid)
    root = dl.create_store(tmp_path / 'cd1' / 'devA.zarr', 'devA', 'cd1')
    Qi = np.full(len(F_THIS), 1e5)
    Qi[1] = 2e5
    Qc = np.full(len(F_THIS), 4e4)
    Qc[3] = np.inf
    make_sweep(root, F_THIS, Qi, Qc)
    return root, other_path


def test_match_table_and_summary(stores):
    """
    One row per one-to-one pair and per resonance of the other groups,
    with both fits (found by frequency, whatever their row order); the
    changes only where both values are valid and finite; the counts,
    rates and text.
    """
    root, other_path = stores
    grp = make_match(root, other_path, 'cd0')
    t = mr.match_table(root, grp)
    assert len(t) == 4 + 3 + 1 + 1
    one = t[t['match'] == mr.ONE_TO_ONE].reset_index(drop = True)
    assert one['res_idx'].tolist() == [0, 1, 2, 3]
    assert one['res_idx_other'].tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(one['df_f'], -1e-3, rtol = 1e-9)
    np.testing.assert_allclose(one['fr'], F_THIS[:4])
    np.testing.assert_allclose(one['fr_other'], F_OTHER[:4])
    assert one['Qi_ratio'][0] == pytest.approx(1.)
    assert one['Qi_ratio'][1] == pytest.approx(2.)
    # Qi of the other's third resonance is not valid; Qc here is inf
    assert np.isnan(one['Qi_ratio'][2]) and np.isnan(one['Qc_ratio'][3])
    assert one['Qi_pull'][1] == pytest.approx(1e5 / np.hypot(2e3, 1e3))
    assert set(t['match']) == {mr.ONE_TO_ONE, '2:1', mr.ONLY_THIS,
                               mr.ONLY_OTHER}
    assert t.loc[t['match'] == '2:1', 'ambiguous'].all()
    assert (t.loc[t['match'] == mr.ONLY_OTHER, 'res_idx'] == -1).all()
    s = mr.match_summary(t, grp)
    assert s['counts'] == {mr.ONE_TO_ONE: 4, '2:1': 1, mr.ONLY_THIS: 1,
                           mr.ONLY_OTHER: 1}
    assert s['rate_this'] == pytest.approx(4 / 7)
    assert s['rate_other'] == pytest.approx(4 / 6)
    assert s['n_ambiguous'] == 1 and s['offset_hz'] == -1e6
    assert s['Qi_ratio']['n'] == 3 and s['Qc_ratio']['n'] == 3
    text = mr.summary_text(s, grp)
    assert '4 matched one to one (57.1% of these, 66.7%' in text
    assert '-1.000 MHz' in text and 'could not be opened' not in text
    v = mr.resonator_view(t)
    assert v.index.tolist() == list(range(len(F_THIS)))
    assert v.loc[4, 'matched_with'] == v.loc[5, 'matched_with'] == '5'
    assert v.loc[6, 'match'] == mr.ONLY_THIS and v.loc[6, 'matched_with'] \
        == ''
    assert v.loc[1, 'Qi_ratio'] == pytest.approx(2.)
    assert v.loc[0, 'df_f'] == pytest.approx(-1e-3)
    assert np.isnan(v.loc[2, 'Qi_other']) and np.isnan(v.loc[4, 'df_f'])


def test_other_store_found_beside_this_one(stores):
    """
    A path saved on another computer is replaced by the store of the
    same name in the other cooldown's folder beside this store's; when
    there is none, the other sweep's fit values are blank and the text
    says why.
    """
    root, other_path = stores
    grp = make_match(root, r'X:\data\cd0\devA.zarr', 'cd0')
    other, saved = mr.open_other(root, grp)
    assert other is not None and saved == r'X:\data\cd0\devA.zarr'
    t = mr.match_table(root, grp)
    # Every row with a resonance of the other sweep (not the two 2:1 rows
    # of this sweep, nor the one only in this sweep)
    assert np.isfinite(t['Qi_other']).sum() == len(t) - 3
    grp.attrs['other_cooldown'] = 'cd9'
    assert mr.open_other(root, grp)[0] is None
    t = mr.match_table(root, grp)
    assert not np.isfinite(t['Qi_other']).any()
    assert t['df_f'].isna().all()
    text = mr.summary_text(mr.match_summary(t, grp), grp)
    assert 'could not be opened' in text


def test_site_section(stores, tmp_path):
    """
    The store's inventory and What-was-taken table list the match; its
    section writes the two figures and the CSV, shows the text (no
    table), and links the other device's page when the site has it; the
    resonator table and pages give each resonator its match; a match
    left out of the report gets one line.
    """
    root, other_path = stores
    make_match(root, other_path, 'cd0')
    inv = site.inventory(root)
    assert inv['res_matches'][0]['n_one_to_one'] == 4
    taken = site._taken_table(inv)
    row = taken[taken['kind'] == 'Resonance match'].iloc[0]
    assert '4 one-to-one of 7 and 6' in row['details']
    out_root = tmp_path / 'site'
    out_dir = out_root / 'cd1' / 'devA'
    for d in ('figures', 'data'):
        os.makedirs(out_dir / d)
    os.makedirs(out_root / 'cd0' / 'devA')
    (out_root / 'cd0' / 'devA' / 'index.html').write_text('x', 'utf-8')
    items = site.match_items(root, inv, str(out_dir))
    it = items[0]
    assert it['figures'] == ['figures/devA_res_match0_changes.png',
                             'figures/devA_res_match0_quality.png']
    assert all((out_dir / f).exists() for f in it['figures'])
    assert ('per-resonance CSV', 'data/devA_res_match0.csv') in it['files']
    assert ('devA (cd0) report', '../../cd0/devA/index.html') in it['files']
    assert '4 matched one to one' in it['text']
    assert 'html' not in it
    page = site.versions_html('res_match', items)
    assert 'devA_res_match0_quality.png' in page and '<table>' not in page
    # The resonator table and pages, through a tuning on resonators0
    tune, _ = dl.new_tuning(root, 0)
    dl.save_tones(dl.create_group(tune, 'tones', 'decision'), F_THIS[:5],
                  3e4, -50., np.arange(5))
    inv = site.inventory(root)
    data = site.DeviceData(root, inv)
    assert [g.basename for g, _ in data.matches] == ['res_match0']
    rows = site.resonator_summary(data).set_index('res_idx')
    assert rows.loc[4, 'match'] == '2:1' and rows.loc[4, 'matched_with'] \
        == '5'
    assert rows.loc[1, 'Qi_ratio'] == pytest.approx(2.)
    sections = dict(site.resonator_rows(data, 1))
    m = sections['Resonance match']
    assert m['match_group'].tolist() == ['res_match0']
    assert m['matched_with'].tolist() == ['1']
    dl.set_in_report(root, 'res_match0', False)
    inv = site.inventory(root)
    items = site.match_items(root, inv, str(out_dir))
    assert site.LEFT_OUT in str(items[0])
    assert site.DeviceData(root, inv).matches == []
