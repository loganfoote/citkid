"""
Tests for pipeline quick plots (DataSet.plot and DataSet.plot_full_cal).
"""
import matplotlib.pyplot as plt
import numpy as np
import pytest

from citkid.pipeline import AnalysisRunner, DataSet
from citkid.pipeline import quick_plot

from .synthetic_steps import NT, iq_steps, synthetic_data, ts_steps


@pytest.fixture(scope='module')
def ts_dataset(tmp_path_factory):
    """
    A 'ts' DataSet with the analysis run for row 0 only.

    Returns:
    DS (DataSet): the dataset.
    """
    path = tmp_path_factory.mktemp('ts') / 'ts.zarr'
    DS = DataSet(zarr_path=str(path), cal_yaml_path='ts',
                 custom_cal_steps=ts_steps(synthetic_data()))
    AnalysisRunner(DS, analysis_yaml_path='ts').execute_path(
        data_idx=0, save=True, verbose=False)
    return DS


@pytest.fixture(scope='module')
def iq_dataset(tmp_path_factory):
    """
    An 'iq' DataSet with the analysis run for row 0.

    Returns:
    DS (DataSet): the dataset.
    """
    path = tmp_path_factory.mktemp('iq') / 'iq.zarr'
    DS = DataSet(zarr_path=str(path), cal_yaml_path='iq',
                 custom_cal_steps=iq_steps(synthetic_data()))
    AnalysisRunner(DS, analysis_yaml_path='iq').execute_path(
        data_idx=0, save=True, verbose=False)
    return DS


@pytest.fixture(autouse=True)
def _close_figures():
    """
    Close every figure after each test.
    """
    yield
    plt.close('all')


def _titles(fig):
    """
    Return the texts placed on a figure (panel titles and the main title).
    """
    return [t.get_text() for t in fig.texts]


@pytest.mark.parametrize('plot_type, n_axes', [
    ('raw_data', 3), ('gain_fit', 2), ('s21_rmv', 2), ('circfit', 1),
    ('sparper', 1), ('xcal', 2),
])
def test_plot_each_ts_type(ts_dataset, plot_type, n_axes):
    fig, axs = ts_dataset.plot(0, plot_type)

    assert len(np.atleast_1d(axs)) == n_axes
    assert all(ax.figure is fig for ax in np.atleast_1d(axs))
    assert quick_plot.PLOT_TYPES[plot_type].title in _titles(fig)


def test_plot_title_and_errors(ts_dataset):
    fig, _ = ts_dataset.plot(0, 'gain_fit', title='row 0 gain')
    assert _titles(fig) == ['row 0 gain']
    with pytest.raises(ValueError, match="not recognized"):
        ts_dataset.plot(0, 'nope')
    with pytest.raises(ValueError, match="needs 'iq_popt'"):
        ts_dataset.plot(0, 'iq_fit')  # not in the 'ts' analysis
    with pytest.raises(ValueError, match="not available for data_idx 1"):
        ts_dataset.plot(1, 'circfit')  # analysis not run for row 1


def test_plot_thins_the_timestream(ts_dataset):
    def noise_points(axs):
        return [len(line.get_xdata()) for line in axs[1].lines
                if line.get_label() == 'Noise']

    _, axs = ts_dataset.plot(0, 'raw_data')
    assert noise_points(axs) == [
        quick_plot.DEFAULT_MAX_POINTS if NT > 5000 else NT]
    _, axs = ts_dataset.plot(0, 'raw_data', max_points=500)
    assert noise_points(axs) == [500]
    # nbins: ignored here
    _, axs = ts_dataset.plot(0, 'raw_data', max_points=None, nbins=7)
    assert noise_points(axs) == [NT]


def test_raw_data_plots_i_and_q_vs_time(ts_dataset):
    """GitHub issue 31: the raw-data plot has the timestream's I and Q
    against time (s, from dt), thinned like the IQ plot."""
    _, axs = ts_dataset.plot(0, 'raw_data', max_points=None)
    ax = axs[2]
    assert ax.get_xlabel() == 'Time (s)'
    lines = {line.get_label(): line for line in ax.lines}
    assert set(lines) == {'I', 'Q'}
    zt = np.asarray(ts_dataset.zt[0])
    dt = float(quick_plot._row_value(ts_dataset, 'dt', 0))
    np.testing.assert_allclose(lines['I'].get_ydata(), zt.real)
    np.testing.assert_allclose(lines['Q'].get_ydata(), zt.imag)
    np.testing.assert_allclose(lines['I'].get_xdata()[1], dt)
    _, axs = ts_dataset.plot(0, 'raw_data', max_points=500)
    assert len(axs[2].lines[0].get_xdata()) == min(500, NT)


def test_raw_data_without_a_timestream():
    """Without a timestream the time plot says so; without dt it plots
    against sample number."""
    from citkid.xcal.plot import plot_raw_data
    f = np.linspace(1e8, 1.001e8, 50)
    z = np.exp(1j * f / 1e5)
    _, axs = plot_raw_data(f, z)
    assert axs[2].texts[0].get_text() == 'no timestream'
    _, axs = plot_raw_data(f, z, zt = z[:20])
    assert axs[2].get_xlabel() == 'Sample'


def test_plot_options_reach_the_plot_function(ts_dataset):
    _, ax = ts_dataset.plot(0, 'sparper', nbins=10)
    assert len(ax.lines[0].get_xdata()) <= 10


def test_full_cal_ts_returns_png_and_skips_missing_types(ts_dataset):
    png = ts_dataset.plot_full_cal(0)
    assert png.getvalue()[:8] == b'\x89PNG\r\n\x1a\n'
    assert not plt.get_fignums()                     # the figure was closed

    fig = ts_dataset.plot_full_cal(0, as_figure=True)
    titles = _titles(fig)
    for plot_type in ('raw_data', 'gain_fit', 's21_rmv', 'circfit',
                      'sparper', 'xcal'):
        assert quick_plot.PLOT_TYPES[plot_type].title in titles
    assert 'data_idx 0  (no data for: iq_fit)' in titles
    assert len(fig.axes) == 3 + 2 + 2 + 1 + 1 + 2


def test_full_cal_iq_dataset(iq_dataset):
    fig = iq_dataset.plot_full_cal(0, as_figure=True)
    titles = _titles(fig)

    assert quick_plot.PLOT_TYPES['iq_fit'].title in titles
    assert 'data_idx 0  (no data for: circfit, sparper, xcal)' in titles
    with pytest.raises(ValueError, match='None of the plot types'):
        iq_dataset.plot_full_cal(0, plot_types=['xcal', 'sparper'])


def test_full_cal_shows_a_failing_panel_instead_of_raising(
    ts_dataset, monkeypatch
):
    def broken(*args, **kwargs):
        raise RuntimeError('bad row')

    spec = quick_plot.PLOT_TYPES['xcal']
    monkeypatch.setitem(quick_plot.PLOT_TYPES, 'xcal',
                        spec._replace(func=broken))

    fig = ts_dataset.plot_full_cal(0, as_figure=True)

    assert any('xcal failed' in t.get_text() and 'bad row' in t.get_text()
               for ax in fig.axes for t in ax.texts)


def test_plot_types_are_reserved_names(ts_dataset):
    """``plot`` and ``plot_full_cal`` are methods, not pipeline parameters."""
    reserved = ts_dataset._get_reserved_attrs()
    assert {'plot', 'plot_full_cal'} <= reserved
