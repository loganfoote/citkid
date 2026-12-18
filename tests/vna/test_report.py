"""
Tests of the VNA report export (citkid.vna.report): the figure with the
gain panel, the info text with the cable delay, and the CSVs.
"""
import asyncio
import os
import numpy as np
import pandas as pd
from citkid import daq_layout as dl
from citkid.vna import full_sweep as fs
from citkid.vna.report import export_vna_report


def test_export_vna_report(tmp_path):
    """
    Export a fitted simulated sweep: the plot, the info text with the
    cable delay, the resonator CSV and the gain CSV (frequency, gain in
    dB, phase and its line).
    """
    from citkid.crs.sim import simulate_vna_store
    path = tmp_path / 'sim.zarr'
    root, truth = asyncio.run(simulate_vna_store(
        path, device_kwargs = dict(f_lo = 1.0e9, f_hi = 1.1e9, n_banks = 1,
                                   n_per_bank = 10, pair_frac = 0.),
        verbose = False))
    grp = root['vna0']
    f, z = dl.load_vna_sweep(root, 0)
    grp.create_array('fres_manual', data = truth.fr.values)
    fs.run_full_sweep_fit(f, z, grp, progress = False)
    paths = export_vna_report(path, tmp_path / 'out')
    assert set(paths) == {'plot', 'info', 'csv', 'gain_csv'}
    for p in paths.values():
        assert os.path.exists(p)
    info = open(paths['info'], encoding = 'utf-8').read()
    assert 'Cable delay:' in info and 'ns' in info
    gain = pd.read_csv(paths['gain_csv'])
    assert list(gain.columns) == ['f', 'gain_db', 'phase', 'phase_fit']
    assert np.isfinite(gain['phase_fit']).all()
    assert np.nanmax(np.abs(gain['phase'] - gain['phase_fit'])) < 1.
    table = pd.read_csv(paths['csv'])
    assert len(table) == len(truth)


def test_plot_vna_results_frequency_axis():
    """
    The frequency axis is in MHz with thousands separators.
    """
    import matplotlib
    matplotlib.use('Agg')
    from citkid.vna.report import plot_vna_results
    f = np.linspace(1.0e9, 2.5e9, 20000)
    y = np.ones_like(f, dtype = complex)
    fr = np.array([1.2e9, 2.3e9])
    table = pd.DataFrame(dict(
        fr = fr, Qr = [2e4, 3e4], Qi = [4e4, 5e4], Qc = [4e4, 6e4],
        phi = [0.1, -0.1], valid_fr = [True, True], valid_Qi = [True, True],
        valid_Qc = [True, True], valid_phi = [True, True]))
    fig = plot_vna_results(f, y, table)
    ax = fig.axes[-1]
    assert ax.get_xlabel() == 'Frequency (MHz)'
    assert ax.xaxis.get_major_formatter()(1500., 0) == '1,500'
    lo, hi = ax.get_xlim()
    assert 1100 < lo < 1200 and 2300 < hi < 2500
    matplotlib.pyplot.close(fig)
