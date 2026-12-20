"""
Tests of the PSD group figure in citkid.pipeline.report: Im Sxx is drawn
beside Sxx when the calibration gives it (pole inversion), and not
otherwise.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from citkid.pipeline import report  # noqa: E402


def _group(with_imag):
    """
    A small PSD group's tables: 3 tones, 50 binned frequencies.

    Parameters:
    with_imag (bool): include Im Sxx.

    Returns:
    points, spectra, stats, f_reduced: as ``plot_psd_group`` takes them.
    """
    rng = np.random.default_rng(0)
    f = np.geomspace(0.1, 1e4, 50)
    n = 3
    sxx = 1e-17 * (1 + 1 / f) * rng.uniform(0.8, 1.2, (n, len(f)))
    spectra = dict(f = f, sxx = sxx, sxx_cn = 0.5 * sxx, spar = 1e-9 * sxx,
                   sper = 1e-10 * sxx)
    if with_imag:
        spectra['sxx_imag'] = 0.3 * sxx
    f_reduced = np.array(report.POINT_FREQS)
    d = dict(timestream = ['timestream0'] * n, res_idx = np.arange(n),
             fres = 4e8 + 1e6 * np.arange(n), offres = np.zeros(n, bool),
             bad = np.zeros(n, bool))
    for fr in f_reduced:
        d[f'sxx_{fr:g}'] = np.full(n, 1e-17)
        d[f'sxx_cn_{fr:g}'] = np.full(n, 5e-18)
        d[f'sfactor_{fr:g}'] = np.full(n, 3.)
    stats = dict(on = report.spectra_stats(spectra, np.ones(n, bool)))
    return pd.DataFrame(d), spectra, stats, f_reduced


def _labels(fig):
    """The top panel's legend labels."""
    return [t.get_text() for t in fig.axes[0].get_legend().get_texts()]


def test_im_sxx_is_drawn_with_sxx():
    fig = report.plot_psd_group(*_group(True), title = 'g')
    labels = _labels(fig)
    plt.close(fig)
    assert 'Im Sxx (dissipation)' in labels
    assert 'raw' in labels and 'correlated noise removed' in labels


def test_loop_noise_labels():
    """spar is r theta (along the loop: frequency), sper is A (across it:
    dissipation)."""
    fig = report.plot_psd_group(*_group(False))
    labels = [t.get_text() for ax in fig.axes if ax.get_legend()
              for t in ax.get_legend().get_texts()]
    plt.close(fig)
    assert 'parallel (frequency)' in labels
    assert 'perpendicular (dissipation)' in labels


def test_no_im_sxx_without_the_dissipation_quadrature():
    points, spectra, stats, f_reduced = _group(False)
    assert 'sxx_imag_mean' not in stats['on']
    fig = report.plot_psd_group(points, spectra, stats, f_reduced)
    labels = _labels(fig)
    plt.close(fig)
    assert not any('Im Sxx' in t for t in labels)
