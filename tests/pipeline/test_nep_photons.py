"""
Tests of the NEP from photon pulse heights (citkid.pipeline.nep_photons
and the review window).
"""
import numpy as np
import pytest
import zarr
from citkid import daq_layout as dl
from citkid.pipeline import nep_photons as npx
from citkid.qt_compat import get_qapp
from citkid.signal import photons as ph


@pytest.fixture
def qapp():
    """
    Return the QApplication.

    Returns:
    app (QApplication): the application.
    """
    return get_qapp()


def fake_photons(tmp_path, n = 4, seed = 0):
    """
    Make a photon result with Gaussian height peaks: 5% wide, 1000
    pulses per tone (tone 1 has 30%, tone 2 is bad, tone 3 unlit).

    Parameters:
    tmp_path (Path): folder.
    n (int): tones.
    seed (int): random seed.

    Returns:
    root (zarr.Group): the store root.
    grp (zarr.Group): the result (photons/test).
    """
    rng = np.random.default_rng(seed)
    root = zarr.open_group(str(tmp_path / 'p.zarr'), mode = 'w')
    grp = dl.create_group(dl.require_group(root, 'photons', 'analysis'),
                          'test', 'analysis')
    dt = 2.6e-5
    grp.attrs.update(dict(run = 'ts0', name = 'laser', tone_set = 0, dt = dt,
                          calibration = 'ts_cal0', source = 'tune0/cal0'))
    rows = np.arange(n)
    dl.write_array(grp, 'rows', rows)
    dl.write_array(grp, 'res_idxs', 100 + rows)
    dl.write_array(grp, 'status', np.array([''] * n))
    dl.write_array(grp, 'hmin', np.full(n, 4.))
    dl.write_array(grp, 'hmax', np.full(n, 12.))
    dl.write_array(grp, 'sigma_y', np.full(n, 0.2))
    dl.write_array(grp, 'tau', np.full(n, 1.5e-3))
    dl.write_array(grp, 'h_ph', np.full(n, 8.))
    dl.write_array(grp, 'rate_ph', np.full(n, 2.))
    dl.write_array(grp, 'lit', np.array([True, True, True, False]))
    dl.write_array(grp, 'bad', np.array([False, False, True, False]))
    dl.write_array(grp, 'bad_reason', np.array(['', '', 'high noise', '']))
    t = np.arange(200) * dt
    avg = np.concatenate((np.zeros(20), -8e-6 * np.exp(-t[:180] / 1.5e-3)))
    dl.write_array(grp, 'avg_pulse', np.tile(-avg, (n, 1)))
    dl.write_array(grp, 'p', np.full(n, 20.))
    pulses = dl.create_group(grp, 'pulses', 'analysis')
    row, h, mult, inw = [], [], [], []
    for r in rows:
        width = 0.3 if r == 1 else 0.05
        hh = rng.normal(8., 8. * width, 1000)
        # A pile-up tail below and a few coincident pulses
        hh = np.concatenate((hh, rng.uniform(4., 7., 80)))
        m = np.zeros(len(hh), dtype = np.int64) + 1
        m[:20] = 3
        row.append(np.full(len(hh), r))
        h.append(hh)
        mult.append(m)
        inw.append((hh >= 4.) & (hh <= 12.))
    dl.write_array(pulses, 'row', np.concatenate(row).astype(np.int64))
    dl.write_array(pulses, 'h', np.concatenate(h))
    dl.write_array(pulses, 'mult', np.concatenate(mult))
    dl.write_array(pulses, 'in_window', np.concatenate(inw))
    return root, grp


def test_fit_height_peak_and_nep():
    """
    The peak fit finds the Gaussian's centre and width despite a tail
    below it; the NEP follows sigma E / sqrt(tau); too few heights or
    bins raise.
    """
    rng = np.random.default_rng(1)
    h = np.concatenate((rng.normal(8., 0.4, 5000), rng.uniform(2., 6., 500)))
    mu, sigma, (x, counts, popt) = ph.fit_height_peak(h, 2., 12.)
    assert mu == pytest.approx(8., abs = 0.05)
    assert sigma == pytest.approx(0.4, rel = 0.1)
    assert len(x) == 120 and counts.sum() == len(h) and popt[1] == mu
    assert ph.photon_energy(1550e-9) == pytest.approx(1.28e-19, rel = 0.01)
    assert ph.photon_nep(0.05, 1e-3, 1550e-9) == pytest.approx(
        0.05 * 1.28e-19 / np.sqrt(1e-3), rel = 0.01)
    assert np.isnan(ph.photon_nep(0.05, np.nan, 1550e-9))
    with pytest.raises(ValueError, match = 'too few'):
        ph.fit_height_peak(h[:5], 2., 12.)
    with pytest.raises(ValueError, match = 'bins'):
        ph.fit_height_peak(np.full(100, 8.), 2., 12., nbins = 10)


def test_hist_fits_round_trip():
    f = npx.HistFits(nbins = 100, fit_nsigma = 2.)
    f.set_fit(5, 60, 3.)
    f.set_bad(6, 'bad fit')
    f.limits['nep'] = [1e-20, 1e-18]
    f.mark_reviewed(5)
    assert f.for_tone(5) == dict(nbins = 60, fit_nsigma = 3.)
    assert f.for_tone(7) == dict(nbins = 100, fit_nsigma = 2.)
    back = npx.HistFits.from_dict(f.to_dict())
    assert back.for_tone(5) == f.for_tone(5) and back.is_bad(6)
    assert back.limits == f.limits and back.reviewed == {5}
    f.set_fit_all(80, 2.5)
    assert not f.has_own(5) and f.for_tone(5)['nbins'] == 80
    f.clear_bad(6)
    assert not f.is_bad(6)


def test_analyze_and_save(tmp_path):
    """
    Per tone: the single-tone pulses in the window are histogrammed,
    the width and the NEP come out, bad and unlit tones are left out,
    and the result saves with its histograms.
    """
    root, grp = fake_photons(tmp_path)
    heights = npx.tone_heights(grp)
    assert sorted(heights) == [0, 1, 2, 3]
    # The coincident pulses are left out
    assert len(heights[0]) == 1080 - 20
    ctx = npx.tone_context(grp)
    assert ctx[2]['bad'] and not ctx[3]['lit'] and ctx[0]['tau'] == 1.5e-3
    s = npx.NepSettings(wavelength_nm = 1550., eta_pb = 0.1,
                        target_wavelength_um = 25., target_eta_pb = 0.3)
    fits = npx.HistFits()
    # Too few pulses: no estimate
    few = npx.analyze_result(grp, npx.NepSettings(min_pulses = 5000), fits,
                             heights = heights, ctx = ctx)
    assert few[0] == '1060 pulses, fewer than 5000'
    results = npx.analyze_result(grp, s, fits, heights = heights, ctx = ctx)
    r0 = results[0]
    assert r0['sigma_frac'] == pytest.approx(0.05, rel = 0.15)
    assert r0['noise_frac'] == pytest.approx(0.2 / r0['mu_h'])
    assert r0['nep_hist'] == pytest.approx(
        r0['sigma_frac'] * ph.photon_energy(1550e-9) / np.sqrt(1.5e-3))
    assert r0['nep_hist_target'] == pytest.approx(r0['nep_hist'] / 3.)
    assert results[1]['sigma_frac'] > 3 * r0['sigma_frac']
    assert results[2].startswith('marked bad in the photon result: high')
    assert results[3] == 'unlit'
    assert 0 < r0['pileup_frac'] < 0.05
    good, n_bad, n_failed = npx.summary(results, fits, ctx)
    assert len(good) == 2 and n_bad == 0 and n_failed == 2
    fits.set_bad(101, 'bad fit')
    assert npx.summary(results, fits, ctx)[1] == 1
    out = dl.create_group(npx.results_group(root), 'nep0', 'analysis')
    npx.save_result(out, grp, results, fits, s, ctx)
    assert npx.list_results(root) == ['nep0']
    assert out.attrs['photons'] == 'photons/test' and out.attrs['run'] == 'ts0'
    assert out['status'][:].tolist()[2:] == [
        'marked bad in the photon result: high noise', 'unlit']
    assert np.isnan(out['nep_hist_target'][:][2:]).all()
    assert out['bad'][:].tolist() == [False, True, False, False]
    assert out['hist_x'].shape == (4, 120) and np.isfinite(
        out['hist_counts'][:][0]).all()
    assert 'tones estimated' in npx.describe_result(out)
    assert 'nep0' in npx.describe_results(root)
    # The figure: both wavelengths, or the target alone when the photons
    # are at it
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    grp.attrs['source'] = ''
    import citkid.pipeline.report as treport
    monkey = treport.tone_frequencies
    treport.tone_frequencies = lambda r, g: np.full(4, 1e9)
    try:
        fig = npx.figure(root, out, 'nep0')
        assert len(fig.axes[0].get_lines()) == 4
        plt.close(fig)
        out.attrs['settings'] = dict(out.attrs['settings'],
                                     wavelength_nm = 25000.,
                                     target_wavelength_um = 25.)
        fig = npx.figure(root, out, 'nep0')
        assert len(fig.axes[0].get_lines()) == 2
        assert all('25.0 um' in l.get_label()
                   for l in fig.axes[0].get_lines())
        plt.close(fig)
    finally:
        treport.tone_frequencies = monkey
    assert npx.same_wavelength(25000., 25.) and \
        npx.same_wavelength(1550., 1.56) and not npx.same_wavelength(1550.,
                                                                    25.)
    assert not npx.same_wavelength(None, 25.)


def test_window(qapp, tmp_path):
    """
    The window lists the tones with their NEP, shows the histogram and
    the pulse, applies bins and fit width to a tone or all, marks fits
    bad with the registry, and the overview flags the outliers.
    """
    from citkid.pipeline.interactive.nep_histograms import (
        NepHistogramWindow, OVERVIEW)
    root, grp = fake_photons(tmp_path)
    heights = npx.tone_heights(grp)
    ctx = npx.tone_context(grp)
    s = npx.NepSettings()
    fits = npx.HistFits()
    results = npx.analyze_result(grp, s, fits, heights = heights, ctx = ctx)
    calls = []

    def refit(rows, f):
        """
        Fit some tones again, recording the rows.
        """
        calls.append(list(rows))
        return npx.analyze_result(grp, s, f, rows = rows, heights = heights,
                                  ctx = ctx)

    win = NepHistogramWindow(ctx, results, fits, refit, s, root = root,
                             stage = 'nep_photons/nep0')
    assert win.tone_list.count() == 4
    assert win.tone_list.item(0).text().startswith('* res 100: ')
    assert 'W/rtHz' in win.tone_list.item(0).text()
    assert 'no estimate: unlit' in win.tone_list.item(3).text()
    assert len(win.hist_curve.getData()[0]) == 121
    assert len(win.pulse_curve.getData()[0]) > 100
    assert 'NEP at 25 um' in win.status.text()
    # Apply to this tone, then to all
    win.nbins_box.setValue(60)
    win.nsig_box.setValue(2.)
    win.apply()
    assert calls == [[0]] and fits.for_tone(100)['nbins'] == 60
    assert fits.for_tone(101)['nbins'] == 120
    assert '60 bins' in win.status.text()
    win.scope_all.setChecked(True)
    win.apply()
    assert calls[-1] == [0, 1, 2, 3] and fits.nbins == 60 and \
        not fits.has_own(100) and win.scope_tone.isChecked()
    # Mark bad with a reason, in the registry too; again clears
    win.tone_list.setCurrentRow(1)
    win._ask_reason = lambda: 'bad fit'
    win.toggle_bad()
    assert fits.is_bad(101) and win.tone_list.item(1).text().startswith('x')
    assert set(dl.bad_tones(root, 'nep_photons/nep0')) == {101}
    assert win.status.text().startswith('BAD: bad fit')
    win._ask_note = lambda: 'wide'
    win.add_note()
    assert [e['kind'] for e in dl.tone_marks(root, 101)] == ['bad', 'note']
    win.toggle_bad()
    assert not fits.is_bad(101) and dl.bad_tones(root) == {}
    # The overview: values per tone, the tones without one are outside;
    # a limit on the width flags the wide tone
    v = win.overview_values()
    assert set(v) == {k for k, _ in OVERVIEW}
    assert np.isfinite(v['nep'][:2]).all() and np.isnan(v['nep'][2:]).all()
    assert win.outside_limits() == {2, 3}
    fits.limits['sigma_frac'] = [0., 0.1]
    assert win.outside_limits() == {1, 2, 3}
    win.set_only_outside(True)
    assert win.tone_list.count() == 3 + (1 if win.current() == 0 else 0)
    win.open_overview()
    assert win.overview is not None and win.overview.isVisible()
    win.overview.close()
    win.select_tone(0)
    assert win.current() == 0
    win.close()
