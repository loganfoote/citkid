"""
Tests for streaming a tuning: the simulated board's streams, chunk
planning, ``stream_tone_sets``, and the timestream window.
"""
import asyncio
import time
import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from citkid import daq_layout as dl
from citkid.crs import util
from citkid.crs.procedures import SweepCancelled, stream_batch
from citkid.crs.procedures import (
    calibrate_tone_set, calibration_in_frame, plan_stream_chunks,
    stream_tone_sets, tones_written, write_set_tones, write_stream_chunk
)
from citkid.crs.sim import DEFAULT_PULSES, SimulatedCRS
from citkid.crs.stream_gui import MODES, StreamWindow, load_run_view
from citkid.vna import simulate as sim

SMALL = dict(f_lo = 1.0e9, f_hi = 1.1e9, n_banks = 1, n_per_bank = 12,
             pair_frac = 0.)


def make_crs(global_control = True):
    """
    Make a simulated board with a small device.

    Parameters:
    global_control (bool): session control. Default True.

    Returns:
    crs (SimulatedCRS): the board.
    """
    rng = np.random.default_rng(0)
    return SimulatedCRS(sim.draw_device(rng, **SMALL),
                        sim.draw_gain(rng, f_lo = 1e8, f_hi = 5e9),
                        module_idxs = (1, 2), global_control = global_control)


def make_tuning(tmp_path, crs):
    """
    Make a store with a tuning of the simulated device's resonators in two
    tone sets (module 1 in set 0, modules 1 and 2 in set 1).

    Parameters:
    tmp_path (pathlib.Path): directory.
    crs (SimulatedCRS): the board.

    Returns:
    root (zarr.Group): store root.
    tune (zarr.Group): the tuning.
    """
    root = dl.create_store(tmp_path / 's.zarr', 'd', 'c')
    fres = crs.truth.fr.values
    n = len(fres)
    dl.save_resonators(root, 0, fres, crs.truth.Qr.values / 5, 'test',
                       Qr = crs.truth.Qr.values)
    tune, _ = dl.new_tuning(root, 0)
    tone_set = (np.arange(n) >= n // 2).astype(int)
    tone_module = np.where((tone_set == 1) & (np.arange(n) % 2 == 0), 2, 1)
    ncos = [{'1': 1.05e9}, {'1': 1.05e9 + 1e3, '2': 1.05e9 - 1e3}]
    dl.write_tune_config(tune, dict(dl.tune_config(crs), tone_sets = ncos))
    dl.save_tones(dl.create_group(tune, 'tones', 'decision'), fres,
                  crs.truth.Qr.values / 5, -55., np.arange(n),
                  tone_set = tone_set, tone_module = tone_module)
    return root, tune


def test_plan_stream_chunks():
    tm = np.array([1] * 300 + [2] * 200 + [3] * 50)
    for dec in range(7):
        chunks = plan_stream_chunks(tm, dec)
        # Every tone once
        np.testing.assert_array_equal(np.sort(np.concatenate(chunks)),
                                      np.arange(len(tm)))
        for c in chunks:
            mods = sorted(set(tm[c].tolist()))
            per_module, total = util.max_stream_tones(dec, len(mods))
            assert len(c) <= total
            assert all(np.sum(tm[c] == m) <= per_module for m in mods)
    assert len(plan_stream_chunks(tm, 6)) == 1
    # Stage 0: one module at a time, 128 tones each
    assert [len(c) for c in plan_stream_chunks(tm, 0)] == \
        [128, 128, 44, 128, 72, 50]
    assert plan_stream_chunks([], 0) == []


@pytest.mark.asyncio
async def test_simulated_streams():
    crs = make_crs(global_control = False)
    fres = crs.truth.fr.values[:4]
    with pytest.raises(RuntimeError, match = 'write tones'):
        await crs.stream_to_memory(1., 6)
    await write_stream_chunk(crs, fres, -55., [1, 1, 2, 2],
                             {'1': 1.05e9, '2': 1.04e9})
    zt = await crs.stream_to_memory(2., 6)
    assert zt.shape == (4, round(2 * util.get_sample_freq(6)))
    # Without global control, only the board's stage
    with pytest.raises(RuntimeError, match = 'global control'):
        await crs.stream_to_memory(0.1, 0)
    # Per-sample noise: the 100-sample sweep noise times 10
    g = np.abs(sim.gain_s21(fres, crs.gain))
    sigma = np.std(zt.real, axis = 1) / g
    np.testing.assert_allclose(sigma, 10 ** (-crs.snr_db / 20) * 10,
                               rtol = 0.15)
    crs.global_control = True
    # Two modules exceed the frame rate at stage 0; one is fine
    with pytest.raises(ValueError, match = 'frames/s'):
        await crs.stream_to_memory(0.05, 0)
    await write_stream_chunk(crs, fres, -55., [1] * 4, {'1': 1.05e9})
    z0 = await crs.stream_to_memory(0.05, 0)
    # A shared session (modules 1 and 2) puts the board back at stage 6
    assert crs.shared and crs.dec_stage == 6
    assert np.std(z0.real, axis = 1)[0] / g[0] > 7 * sigma[0]
    # Too many tones per module for stage 0
    await write_stream_chunk(crs, np.full(130, 1.05e9), -55., [1] * 130,
                             {'1': 1.05e9})
    with pytest.raises(ValueError):
        await crs.stream_to_memory(0.05, 0)


@pytest.mark.asyncio
async def test_simulated_pulses():
    """
    With ``pulses``, streams hold photon pulses on each tone and HEEs
    on every tone at once, at the logged samples; without, none are logged.
    """
    crs = make_crs(global_control = True)
    crs.snr_db = 120.
    fres = crs.truth.fr.values[:4]
    await write_stream_chunk(crs, fres, -55., [1] * 4, {'1': 1.05e9})
    await crs.stream_to_memory(0.05, 0)
    assert crs.pulse_log == []
    crs.pulses = dict(DEFAULT_PULSES, rate = 100., hee_rate = 50.)
    zt = await crs.stream_to_memory(0.2, 0)
    log = crs.pulse_log[-1]
    assert log['n'] == zt.shape[1] and list(log['rows']) == [0, 1, 2, 3]
    assert len(log['hee']) > 0
    assert log['hee_x'].shape == (4, len(log['hee']))
    for k in range(4):
        dev = np.abs(zt[k] - np.median(zt[k]))
        jump = np.diff(dev)
        noise = np.median(np.abs(jump))
        # Pulses rise in one sample: |z - z0| jumps up at every logged
        # pulse start (photons of this tone, HEEs of all tones)
        true = np.union1d(log['photons'][k], log['hee'])
        true = true[true > 0]
        assert np.all(jump[true - 1] > 20 * noise)
        # and almost nowhere else
        assert np.sum(jump > 20 * noise) < 1.1 * len(true) + 2
    crs.pulses = None


@pytest.mark.asyncio
async def test_stream_tone_sets(tmp_path):
    crs = make_crs()
    await crs.attach()
    root, tune = make_tuning(tmp_path, crs)
    n = len(crs.truth)
    said = []
    kw = dict(npoints_fine = 40, npoints_gain = 10, verbose = False,
              status = said.append)
    with pytest.raises(ValueError, match = 'name'):
        await stream_tone_sets(crs, tune, ' ', 1., 6, **kw)
    reports = []
    paths = await stream_tone_sets(crs, tune, 'dark', 0.5, 6,
                                   notes = 'lights off',
                                   progress = lambda d, t: reports.append(
                                       (d, t)), **kw)
    # The run is ts0 of the tuning: a calibration sweep per tone set (taken
    # and saved as cal0 and cal1, since none was given), each with a write
    # of its tones holding the stream
    assert paths == ['tune0/cal0/write0/ts0', 'tune0/cal1/write0/ts0']
    assert [c['name'] for c in dl.calibrations(tune)] == ['cal0', 'cal1']
    assert [c['tone_set'] for c in dl.calibrations(tune)] == [0, 1]
    runs = dl.stream_runs(root)
    assert len(runs) == 1 and runs[0]['paths'] == paths
    run = runs[0]
    assert run['name'] == 'dark' and run['notes'] == 'lights off'
    assert run['tuning'] == 'tune0' and run['group'] == 'ts0'
    assert run['tone_sets'] == [0, 1] and run['complete']
    assert run['calibrations'] == {'0': 'tune0/cal0', '1': 'tune0/cal1'}
    assert run['nsamples'] == round(0.5 * util.get_sample_freq(6))
    for s in (0, 1):
        cal = tune[f'cal{s}']
        assert cal.attrs['tone_set'] == s and cal.attrs['complete']
        rows = np.flatnonzero(tune['tones/tone_set'][:] == s)
        w = cal['write0']
        assert w.attrs['tones_reused'] is False
        np.testing.assert_array_equal(w['sweep_rows'][:],
                                      np.arange(len(rows)))
        np.testing.assert_array_equal(w['res_idxs'][:], rows)
        ts = w['ts0']
        assert ts.attrs['name'] == 'dark' and ts.attrs['run'] == 0
        assert ts['z'].shape == (2, len(rows),
                                 round(0.5 * util.get_sample_freq(6)))
        zt = (ts['z'][0] + 1j * ts['z'][1]) * ts['counts_to_s21'][:][:, None]
        assert np.all(np.isfinite(zt))
    assert dl.stream_runs(root, 'tune1') == []
    assert any('calibration' in m for m in said)
    # Progress: sweeps in points, streams in samples, each ending complete
    assert reports and all(d <= t for d, t in reports)
    n0 = int(np.sum(tune['tones/tone_set'][:] == 0))
    assert (n0 * 50, n0 * 50) in reports
    ns = round(0.5 * util.get_sample_freq(6))
    assert (ns, ns) in reports and reports[-1] == (ns, ns)
    # Stage 0 needs chunks: one module at a time in set 1. Set 1's NCOs
    # were set last, so cal1 is in frame and used; cal0 (set 0, whose
    # module 1 was set again for set 1) is out of frame and set 0 is
    # calibrated again (cal2), which puts set 1 out of frame in turn
    # (cal3): one tone set at a time
    cals = {0: 'tune0/cal0', 1: tune['cal1']}
    assert not calibration_in_frame(crs, tune['cal0'])
    assert calibration_in_frame(crs, tune['cal1'])
    said.clear()
    with pytest.raises(ValueError, match = "named 'dark'"):
        await stream_tone_sets(crs, tune, 'dark', 0.5, 6, **kw)
    paths = await stream_tone_sets(crs, tune, 'fast', 0.02, 0,
                                   calibrations = cals, **kw)
    assert paths == ['tune0/cal2/write0/ts1', 'tune0/cal3/write0/ts1',
                     'tune0/cal3/write1/ts1']
    assert [c['name'] for c in dl.calibrations(tune)] == \
        ['cal0', 'cal1', 'cal2', 'cal3']
    assert dl.stream_runs(root)[1]['calibrations'] == {'0': 'tune0/cal2',
                                                       '1': 'tune0/cal3'}
    assert sum('out of frame' in m for m in said) == 2
    w = [root[p.rsplit('/', 1)[0]] for p in paths[1:]]
    mods = tune['tones/tone_module'][:][tune['tones/tone_set'][:] == 1]
    for g in w:
        assert len(set(mods[g['sweep_rows'][:]].tolist())) == 1
    assert [r['name'] for r in dl.stream_runs(root)] == ['dark', 'fast']
    assert n == tune['tones/fres'].shape[0]
    # Tones left on the board are not written again by the next run of
    # the same tones from the same calibration (set 1 is current): the
    # next stream goes under the same write
    n1 = int(np.sum(tune['tones/tone_set'][:] == 1))
    cals = {1: 'tune0/cal3'}
    written = {}
    paths = await stream_tone_sets(crs, tune, 'a', 0.1, 6, set_idxs = [1],
                                   calibrations = cals, written = written,
                                   keep_tones = True, **kw)
    assert paths == ['tune0/cal3/write2/ts2']
    assert written['tone_set'] == 1 and written['calibration'] == \
        'tune0/cal3' and len(written['rows']) == n1
    assert written['write'] == 'tune0/cal3/write2'
    assert root['tune0/cal3/write2'].attrs['tones_reused'] is False
    assert len(dl.calibrations(tune)) == 4
    said.clear()
    paths = await stream_tone_sets(crs, tune, 'b', 0.1, 6, set_idxs = [1],
                                   calibrations = cals, written = written,
                                   keep_tones = True, **kw)
    assert paths == ['tune0/cal3/write2/ts3']
    assert any('already written' in m for m in said)
    assert sorted(k for k in root['tune0/cal3/write2'].keys()
                  if k.startswith('ts')) == ['ts2', 'ts3']
    assert dl.stream_runs(root)[3]['calibration'] == 'tune0/cal3'
    # Tones put on the board without a write group (a preview capture)
    # get a write of their own: no 'write' in ``written`` used to be a
    # TypeError from zarr (None in root)
    written.pop('write')
    paths = await stream_tone_sets(crs, tune, 'b2', 0.1, 6, set_idxs = [1],
                                   calibrations = cals, written = written,
                                   keep_tones = True, **kw)
    assert paths == ['tune0/cal3/write3/ts4']
    assert written['write'] == 'tune0/cal3/write3'
    # A run that fails before saving a stream leaves no record; one that
    # fails later keeps its (incomplete) record
    bad_dec = 99
    with pytest.raises(ValueError):
        await stream_tone_sets(crs, tune, 'nope', 0.1, bad_dec,
                               set_idxs = [1], calibrations = cals,
                               written = written, keep_tones = True, **kw)
    assert [r['name'] for r in dl.stream_runs(root)][-1] == 'b2'
    with pytest.raises(ValueError, match = 'not the last'):
        dl.remove_stream_run(tune, 0)
    # Another set means a calibration and a write; not keeping the tones
    # clears them
    paths = await stream_tone_sets(crs, tune, 'c', 0.1, 6, set_idxs = [0],
                                   written = written, **kw)
    assert paths == ['tune0/cal4/write0/ts5']
    assert dl.stream_runs(root)[5]['calibration'] == 'tune0/cal4'
    assert written == {}
    # only_written: nothing is written or calibrated; the board's tones
    # stream as they are, under a write group recording them
    cal4 = root['tune0/cal4']
    with pytest.raises(ValueError, match = 'not on the board'):
        await stream_tone_sets(crs, tune, 'w0', 0.1, 6, set_idxs = [0],
                               calibrations = {0: 'tune0/cal4'},
                               written = written, only_written = True)
    with pytest.raises(ValueError, match = 'missing or out of frame'):
        await stream_tone_sets(crs, tune, 'w0', 0.1, 6, set_idxs = [0],
                               written = written, only_written = True)
    rows = np.arange(2)
    await write_set_tones(crs, cal4, rows, written)
    paths_w = await stream_tone_sets(
        crs, tune, 'w0', 0.1, 6, set_idxs = [0],
        calibrations = {0: 'tune0/cal4'}, written = written,
        keep_tones = True, only_written = True)
    assert paths_w == ['tune0/cal4/write1/ts6']
    assert root['tune0/cal4/write1'].attrs['tones_reused'] is True
    assert len(root['tune0/cal4/write1/fres'][:]) == 2
    assert written['write'] == 'tune0/cal4/write1'
    assert [c['name'] for c in dl.calibrations(tune)][-1] == 'cal4'
    with pytest.raises(ValueError):
        await stream_tone_sets(crs, tune, 'w1', 0.1, 99, set_idxs = [0],
                               calibrations = {0: 'tune0/cal4'},
                               written = written, only_written = True)
    await crs.clear_tones()
    written.clear()
    # Cancelled: a calibration sweep leaves no cal group and clears the
    # tones; a run leaves no stream and no record (the write stays)
    n_cal = len(dl.calibrations(tune))
    with pytest.raises(SweepCancelled):
        await calibrate_tone_set(crs, tune, 0, verbose = False,
                                 cancelled = lambda: True,
                                 npoints_fine = 20, npoints_gain = 10)
    assert len(dl.calibrations(tune)) == n_cal and crs.ntones == 0
    n_runs = len(dl.stream_runs(root))
    await write_set_tones(crs, cal4, rows, written)
    with pytest.raises(util.StreamCancelled):
        await stream_tone_sets(crs, tune, 'gone', 0.1, 6, set_idxs = [0],
                               calibrations = {0: 'tune0/cal4'},
                               written = written, keep_tones = True,
                               only_written = True,
                               cancelled = lambda: True)
    assert len(dl.stream_runs(root)) == n_runs
    assert 'gone' not in [r['name'] for r in dl.stream_runs(root)]
    assert 'ts7' not in root['tune0/cal4/write1']
    assert sorted(root['tune0/cal4'].group_keys()) == \
        ['fine_sweep', 'gain_sweep', 'write0', 'write1']
    await crs.clear_tones()
    written.clear()
    # A stream still being written (no 'dt' yet) is left out of the runs
    g = dl.create_group(root['tune0/cal4/write0'], 'ts9', 'raw')
    g.create_array('z', data = np.zeros((2, 1, 10), dtype = np.int32))
    dl.update_stream_run(tune, 5, paths = paths + ['tune0/cal4/write0/ts9'])
    assert dl.stream_runs(root)[-2]['paths'] == ['tune0/cal4/write0/ts5']
    text = dl.describe_stream_runs(root)
    assert 'ts5: c, tune0, tune0/cal4' in text

@pytest.mark.asyncio
async def test_rebuild_stream_runs(tmp_path):
    """
    An empty ``streams/zarr.json`` (a copy or write cut off) is rebuilt
    from the stream groups: the same records, a stream group that
    cannot be read left out.
    """
    crs = make_crs()
    await crs.attach()
    root, tune = make_tuning(tmp_path, crs)
    kw = dict(npoints_fine = 40, npoints_gain = 10, verbose = False)
    await stream_tone_sets(crs, tune, 'dark', 0.5, 6, notes = 'off', **kw)
    await stream_tone_sets(crs, tune, 'light', 0.5, 6, set_idxs = [0],
                           calibrations = {0: 'tune0/cal0'}, **kw)
    before = dl.stream_runs(root)
    meta = tmp_path / 's.zarr' / 'tune0' / 'streams' / 'zarr.json'
    assert meta.exists()
    meta.write_bytes(b'')
    with pytest.warns(UserWarning, match = 'rebuild_stream_runs'):
        assert dl.stream_runs(root) == []
    root = dl.open_store(tmp_path / 's.zarr', mode = 'a')
    runs = dl.rebuild_stream_runs(root, 'tune0')
    after = dl.stream_runs(root)
    assert len(runs) == len(before) == 2
    keys = ('name', 'notes', 'dec_stage', 'duration_s', 'tone_set',
            'tone_sets', 'calibration', 'calibrations', 'tuning',
            'complete', 'paths', 'run', 'setup', 'resonators', 'tones',
            'nsamples')
    for a, b in zip(before, after):
        assert {k: a.get(k) for k in keys} == {k: b.get(k) for k in keys}
    assert before[0].get('tone_sets') == after[0].get('tone_sets') == [0, 1]
    assert 'tone_sets' not in after[1]
    # A broken stream group is left out of the rebuilt list
    (tmp_path / 's.zarr' / 'tune0' / 'cal2' / 'write0' / 'ts1'
     / 'zarr.json').write_bytes(b'')
    runs = dl.rebuild_stream_runs(root, 'tune0')
    assert [r['run'] for r in runs] == [0]

@pytest.mark.asyncio
async def test_calibrate_and_write_set_tones(tmp_path):
    crs = make_crs()
    await crs.attach()
    root, tune = make_tuning(tmp_path, crs)
    kw = dict(npoints_fine = 40, npoints_gain = 10, verbose = False)
    with pytest.raises(ValueError, match = 'tone set 5'):
        await calibrate_tone_set(crs, tune, 5, **kw)
    said = []
    cal = await calibrate_tone_set(crs, tune, 1, status = said.append,
                                   notes = 'after warm-up', **kw)
    assert cal.path == 'tune0/cal0' and cal.attrs['tone_set'] == 1
    assert cal.attrs['tones'] == 'tune0/tones' and cal.attrs['complete']
    assert cal.attrs['notes'] == 'after warm-up'
    n1 = int(np.sum(tune['tones/tone_set'][:] == 1))
    assert cal['fine_sweep/z'].shape == (n1, 40)
    assert any('cal0' in m for m in said)
    c = dl.calibrations(tune)
    assert len(c) == 1 and c[0]['ntones'] == n1 and \
        c[0]['npoints_fine'] == 40 and c[0]['nsamps'] == 100
    assert c[0]['notes'] == 'after warm-up'
    # write_set_tones writes once, then reuses; a write group gets the
    # tones either way
    written = {}
    rows = np.arange(n1)
    assert not tones_written(written, 1, rows, cal.path)
    fres = await write_set_tones(crs, cal, rows, written)
    assert tones_written(written, 1, rows, cal.path)
    assert not tones_written(written, 1, rows[:2], cal.path)
    assert not tones_written(written, 0, rows, cal.path)
    assert not tones_written(written, 1, rows, 'tune0/cal9')
    g = dl.create_group(tune, 'w', 'raw')
    fres2 = await write_set_tones(crs, cal, rows, written, grp = g)
    np.testing.assert_array_equal(fres, fres2)
    assert g.attrs['tones_reused'] is True
    np.testing.assert_array_equal(g['fres'][:], fres)
    np.testing.assert_array_equal(g['fres_requested'][:], cal['fres'][:])
    assert 'crs_config' in g
    # A failed sweep leaves no calibration behind
    with pytest.raises(Exception):
        await calibrate_tone_set(crs, tune, 1, npoints_fine = 0, **{
            k: v for k, v in kw.items() if k != 'npoints_fine'})
    assert [c['name'] for c in dl.calibrations(tune)] == ['cal0']
    # The calibration is in frame while its modules' NCOs stay: setting
    # them again to the same values is a no-op; another value (another
    # tone set) starts a new frame, and setting them back doesn't restore
    # it
    assert cal.attrs['nco_ids'] == {str(m): crs.nco_ids[m]
                                    for m in (1, 2)}
    assert calibration_in_frame(crs, cal)
    ncos = tune['crs_config'].attrs['config']['tone_sets'][1]
    assert await crs.set_nco({int(m): f for m, f in ncos.items()}) == []
    assert calibration_in_frame(crs, cal)
    assert await crs.set_nco({1: ncos['1'] + 5e6}) == [1]
    assert not calibration_in_frame(crs, cal)
    with pytest.raises(ValueError, match = 'calibrate tone set 1 again'):
        await write_set_tones(crs, cal, rows, {})
    assert await crs.set_nco({1: ncos['1']}) == [1]
    assert not calibration_in_frame(crs, cal)
    assert await crs.set_nco({2: ncos['2']}, force = True) == [2]
    # A run with a stale calibration takes a new one
    said.clear()
    await stream_tone_sets(crs, tune, 'x', 0.05, 6, set_idxs = [1],
                           calibrations = {1: cal}, status = said.append,
                           **kw)
    assert any('out of frame' in m for m in said)
    assert dl.stream_runs(root)[0]['calibration'] == 'tune0/cal1'
    assert calibration_in_frame(crs, tune['cal1'])


@pytest.fixture(scope = 'module')
def qapp():
    """
    Return the QApplication (offscreen).

    Returns:
    app (QApplication): the application.
    """
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def wait_for(cond, timeout = 60.):
    """
    Process Qt events until a condition holds.

    Parameters:
    cond (callable): the condition.
    timeout (float): seconds before failing. Default 60.
    """
    t0 = time.time()
    while not cond():
        QtWidgets.QApplication.processEvents()
        if time.time() - t0 > timeout:
            raise TimeoutError('condition not met')
        time.sleep(0.005)


def test_stream_window(qapp, tmp_path):
    crs = make_crs()
    asyncio.run(crs.attach())
    root, tune = make_tuning(tmp_path, crs)

    async def connect():
        """
        Return the simulated board.

        Returns:
        crs (SimulatedCRS): the board.
        """
        return crs

    win = StreamWindow(
        connect, tune, preview_s = 1., presets = [
            dict(name = 'dark_dec6', dec_stage = 6, duration_s = 0.5,
                 notes = 'dark')],
        sweep_kwargs = dict(npoints_fine = 60, npoints_gain = 10))
    wait_for(lambda: win.crs is not None)
    assert win.name_edit.text() == 'dark_dec6'
    assert win.tune_box.count() == 1 and \
        win.tune_box.currentData() == 'tune0' and \
        'tune0' in win.windowTitle()
    # Nothing runs before the selected set has a usable calibration
    assert not win.run_btn.isEnabled() and not win.capture_btn.isEnabled()
    assert not win.write_btn.isEnabled()
    assert win.cal_box.count() == 0 and win.cal is None
    # The sweep settings start from sweep_kwargs and go to the sweep
    assert win.cal_params['npoints_fine'].value() == 60
    win.cal_params['npoints_fine'].setValue(50)
    assert win.cal_kwargs()['npoints_fine'] == 50 and \
        win.cal_kwargs()['npoints_gain'] == 10
    win.set_box.setCurrentIndex(1)
    # Notes typed for this calibration are saved with it, shown in the
    # list, and the box is emptied for the next one
    assert win.cal_notes_edit.toPlainText() == ''
    win.cal_notes_edit.setPlainText('fridge at 100 mK\nlights off')
    win.calibrate()
    assert win.progress.maximum() == 0 or not win.worker.busy
    wait_for(lambda: win.cal is not None and not win.worker.busy)
    assert win.cal['set'] == 1 and win.cal['name'] == 'cal0'
    assert tune['cal0'].attrs['tone_set'] == 1
    assert tune['cal0'].attrs['notes'] == 'fridge at 100 mK\nlights off'
    assert win.cal_notes_edit.toPlainText() == ''
    assert tune['cal0/fine_sweep/z'].shape[1] == 50
    assert win.cal_box.count() == 1 and win.cal_box.currentData() == 'cal0'
    assert win.cal_box.currentText().endswith(' - fridge at 100 mK lights off')
    # Nothing streams until the tones are written; the write box plans
    # the set's chunks for its stage (all of it at stage 6, one
    # module's worth at stage 0)
    assert win.write_btn.isEnabled() and not win.clear_btn.isEnabled()
    assert not win.capture_btn.isEnabled() and not win.run_btn.isEnabled()
    # The progress bar keeps its place, empty, between jobs
    assert not win.progress.isHidden() and win.progress.maximum() == 1
    assert win.progress.value() == 0 and win.written == {}
    n1 = int(np.sum(tune['tones/tone_set'][:] == 1))
    assert win.chunk_box.count() == 1 and \
        win.chunk_box.currentText() == f'{n1} tones'
    win.write_dec.setValue(0)
    assert win.chunk_box.count() > 1 and \
        win.chunk_box.itemText(0).startswith('1 of ')
    win.chunk_box.setCurrentIndex(0)
    win.name_edit.setText('dark_dec6')
    win.capture()
    assert 'Write the tones first' in win.status.text()
    win.write_tones()
    wait_for(lambda: 'written;' in win.status.text() and not win.worker.busy)
    rows0 = np.asarray(win.written['rows'])
    assert 0 < len(rows0) < n1 and win.board_ready()
    assert win.capture_btn.isEnabled() and win.run_btn.isEnabled()
    assert win.clear_btn.isEnabled()
    # A capture streams the chunk on the board (the tone box points at
    # one of its tones): one module at stage 0
    win.tone_box.setCurrentIndex(int(rows0[0]))
    win.preview_dec.setValue(0)
    win.preview_s.setValue(0.05)
    win.capture()
    wait_for(lambda: win.preview is not None and not win.worker.busy)
    r = win.tone_box.currentData()
    mods = tune['tones/tone_module'][:]
    assert r in win.preview['rows']
    assert len(win.preview['rows']) == len(rows0)
    # Stage 0's sample period, though the board is back at stage 6, and
    # the time axis covers the capture's length
    assert win.crs.dec_stage == 6
    assert win.preview['dt'] == pytest.approx(1 / util.get_sample_freq(0))
    win.mode_box.setCurrentIndex(0)
    t = win.ts_plot.listDataItems()[0].xData
    assert t[-1] == pytest.approx(win.preview_s.value(), rel = 0.01)
    assert set(mods[win.preview['rows']].tolist()) == {mods[r]}
    assert win.written['tone_set'] == 1 and \
        win.written['calibration'] == 'tune0/cal0'
    assert 'Tones on the board: ' in win.written_label.text()
    for i, n_ts in zip(range(len(MODES)), (1, 2, 2)):
        win.mode_box.setCurrentIndex(i)
        assert len(win.ts_plot.listDataItems()) == n_ts
        # Loop, stream points, and the tone's point
        assert len(win.iq_plot.listDataItems()) == 3
    # The PSD plot, when asked: one spectrum per series, in the mode's
    # units
    assert win.psd_plot.isHidden() and not win.psd_plot.listDataItems()
    win.psd_box.setChecked(True)
    assert not win.psd_plot.isHidden()
    for i, n_ts in zip(range(len(MODES)), (1, 2, 2)):
        win.mode_box.setCurrentIndex(i)
        curves = win.psd_plot.listDataItems()
        assert len(curves) == n_ts
        assert np.all(curves[0].xData > 0) and np.all(curves[0].yData > 0)
    assert 'SII' in win.psd_plot.getPlotItem().getAxis('left').labelText
    win.psd_box.setChecked(False)
    assert win.psd_plot.isHidden()
    # The x preview is near zero (no photons in the simulation)
    win.mode_box.setCurrentIndex(0)
    x = win.ts_plot.listDataItems()[0].yData
    assert abs(np.mean(x)) < 1e-6
    # R (outside a text box) fits the plots to the data again
    vb = win.ts_plot.getViewBox()
    vb.enableAutoRange(y = False)
    vb.setYRange(-1., 1.)
    assert not vb.autoRangeEnabled()[1]
    win.name_edit.clearFocus()
    win.notes_edit.clearFocus()
    win.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress,
                                      QtCore.Qt.Key_R, QtCore.Qt.NoModifier))
    assert vb.autoRangeEnabled()[1]
    # Run: the selected tone set (1) with its calibration; no name, no run
    win.name_edit.setText('')
    assert not win.run_btn.isEnabled()
    win.name_edit.setText('dark_dec6')
    assert win.run_btn.isEnabled()
    win.run()
    wait_for(lambda: len(win.runs) == 1 and not win.worker.busy)
    assert win.runs[0] == ['tune0/cal0/write0/ts0']
    assert win.runs_list.count() == 1
    runs = dl.stream_runs(root)
    assert runs[0]['name'] == 'dark_dec6' and runs[0]['tone_set'] == 1
    assert 'ts0: dark_dec6' in win.runs_list.item(0).text()
    # The run used the saved calibration (no new one) and streamed the
    # tones on the board as they were (recorded in a write group, not
    # written again)
    assert runs[0]['calibration'] == 'tune0/cal0'
    assert [c['name'] for c in dl.calibrations(tune)] == ['cal0']
    assert root['tune0/cal0/write0'].attrs['tones_reused'] is True
    assert len(root['tune0/cal0/write0/fres'][:]) == len(rows0)
    np.testing.assert_array_equal(win.written['rows'], rows0)
    assert win.written['write'] == 'tune0/cal0/write0'
    # A name is used once: the Run button waits for another one. The
    # next run streams without writing: under the same write
    assert not win.run_btn.isEnabled() and 'exists' in \
        win.run_btn.toolTip()
    win.name_edit.setText('dark_dec6_again')
    assert win.run_btn.isEnabled()
    win.run()
    wait_for(lambda: len(win.runs) == 2 and not win.worker.busy)
    assert win.runs[1] == ['tune0/cal0/write0/ts1']
    # Too many tones for the stage: the run refuses (one chunk of a
    # stage-6 write does not fit stage 0)
    win.write_dec.setValue(6)
    assert win.chunk_box.count() == 1
    win.write_tones()
    wait_for(lambda: 'written;' in win.status.text() and not win.worker.busy)
    assert len(win.written['rows']) == n1
    win.run_dec.setValue(0)
    win.name_edit.setText('too_many')
    win.run()
    assert 'too many for stage 0' in win.status.text()
    assert len(win.runs) == 2
    win.run_dec.setValue(6)
    # Clear tones empties the board: nothing streams until a write
    win.clear_tones()
    wait_for(lambda: 'cleared' in win.status.text() and not win.worker.busy)
    assert win.written == {} and not win.capture_btn.isEnabled()
    assert not win.run_btn.isEnabled() and not win.clear_btn.isEnabled()
    # A second calibration of the set is listed and chosen; the first can
    # be picked again, and a run then uses it
    win.calibrate()
    wait_for(lambda: win.cal['name'] == 'cal1' and not win.worker.busy)
    assert win.cal_box.count() == 2 and win.written == {}
    assert tune['cal1'].attrs['notes'] == ''
    assert ' - ' not in win.cal_box.currentText()
    win.cal_box.setCurrentIndex(0)
    assert win.cal['name'] == 'cal0' and win.chosen[1] == 'cal0'
    win.name_edit.setText('dark_dec6_cal0')
    assert not win.run_btn.isEnabled()
    win.write_tones()
    wait_for(lambda: 'written;' in win.status.text() and not win.worker.busy)
    assert win.run_btn.isEnabled()
    win.run()
    wait_for(lambda: len(win.runs) == 3 and not win.worker.busy)
    assert dl.stream_runs(root)[2]['calibration'] == 'tune0/cal0'
    # Another tone set: nothing until it is calibrated; its calibration
    # sets its NCO, which puts set 1's calibrations out of frame
    win.set_box.setCurrentIndex(0)
    assert win.cal is None and win.cal_box.count() == 0
    assert not win.run_btn.isEnabled() and not win.capture_btn.isEnabled()
    win.calibrate()
    wait_for(lambda: win.cal is not None and not win.worker.busy)
    win.name_edit.setText('dark_dec6_set0')
    assert win.cal['name'] == 'cal2' and not win.run_btn.isEnabled()
    win.write_tones()
    wait_for(lambda: 'written;' in win.status.text() and not win.worker.busy)
    assert win.run_btn.isEnabled()
    win.run()
    wait_for(lambda: len(win.runs) == 4 and not win.worker.busy)
    assert dl.stream_runs(root)[3]['calibration'] == 'tune0/cal2'
    # View a saved run: the first run (set 1, stage 6, one chunk) shows
    # in the plots with its own calibration loop, the set and tone boxes
    # following it; the chunk box offers the run's chunks
    assert not win.view_btn.isEnabled()
    win.runs_list.setCurrentRow(0)
    assert win.view_btn.isEnabled()
    run0 = dl.stream_runs(root)[0]
    assert win.view_chunks.maximum() == run0['n_chunks'] == 1
    assert win.view_label.text().startswith('of 1 (')
    win.view_run()
    wait_for(lambda: win.view is not None and not win.worker.busy)
    v = win.view
    assert v['source'] == 'tune0/cal0/write0/ts0' and v['tone_set'] == 1
    assert v['calibration'] == 'tune0/cal0' and v['chunks'] == (1, 1)
    assert v['zt'].shape == (len(rows0), run0['nsamples']) and \
        v['zt'].dtype == np.complex64
    assert v['f'].shape[0] == len(rows0) and v['z'].shape == v['f'].shape
    # The chosen set and settings stay; the Tone box lists the run's
    assert win.set_box.currentData() == 0
    assert win.tone_box.currentData() in v['rows']
    assert win.tone_box.count() == len(v['rows'])
    assert 'Showing ts0 (dark_dec6)' in win.status.text()
    assert len(win.ts_plot.listDataItems()) >= 1
    assert len(win.iq_plot.listDataItems()) == 3
    # The data match the saved stream
    st = root['tune0/cal0/write0/ts0']
    k = int(np.flatnonzero(v['rows'] == win.tone_box.currentData())[0])
    want = (st['z'][0, k, :] + 1j * st['z'][1, k, :]) * \
        st['counts_to_s21'][k]
    np.testing.assert_allclose(v['zt'][k], want, rtol = 1e-6)
    # A capture replaces the view (of set 0, whose calibration is in
    # frame; set 1's went stale with set 0's NCO)
    win.set_box.setCurrentIndex(0)
    assert win.capture_btn.isEnabled()
    win.capture()
    wait_for(lambda: win.view is None and not win.worker.busy)
    assert win.preview is not None
    # A run without streams can't be viewed; a missing calibration is a
    # KeyError of the loader
    dl.register_stream_run(tune, dict(name = 'empty', paths = [],
                                      tone_set = 1))
    win.runs_list.addItem('empty')
    win.runs_list.setCurrentRow(win.runs_list.count() - 1)
    assert win.view_chunks.maximum() == 1 and \
        win.view_label.text() == 'no streams'
    win.view_run()
    assert 'no streams to show' in win.status.text()
    with pytest.raises(KeyError):
        load_run_view(root, dict(group = 'ts9', paths = []), np.arange(2))
    assert win.runs[3] == ['tune0/cal2/write0/ts3']
    assert [c['tone_set'] for c in dl.calibrations(tune)] == [1, 1, 0]
    assert [c['in_frame'] for c in win.cals] == [False, False, True]
    win.set_box.setCurrentIndex(1)
    assert win.cal is not None and not win.cal['in_frame']
    assert 'stale' in win.cal_box.currentText() and 'stale' in \
        win.status.text()
    assert not win.run_btn.isEnabled() and not win.capture_btn.isEnabled()
    assert not win.write_btn.isEnabled()
    worker = win.worker
    win.close()
    win.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None,
                                             QtCore.QEvent.DeferredDelete)
    assert not worker.running


def test_stream_window_cancel(qapp, tmp_path):
    """
    Cancel stops a calibration (no cal group, tones cleared), a capture
    (nothing shown) and a run (no stream, no record) of the slowed
    simulated board, and the window is idle again after each; it has
    no shortcut.
    """
    crs = make_crs()
    asyncio.run(crs.attach())
    # The board pauses before each sweep pass and stream, so a job can
    # be cancelled while it runs
    orig_sweep, orig_stream = crs.sweep, crs.stream_to_memory

    async def slow_sweep(*args, **kwargs):
        """
        Sweep after a pause.

        Parameters:
        *args, **kwargs: ``SimulatedCRS.sweep`` arguments.

        Returns:
        f, z (np.array): the pass.
        """
        await asyncio.sleep(0.15)
        return await orig_sweep(*args, **kwargs)

    async def slow_stream(*args, **kwargs):
        """
        Stream after a pause.

        Parameters:
        *args, **kwargs: ``SimulatedCRS.stream_to_memory`` arguments.

        Returns:
        zt (np.array): the stream.
        """
        await asyncio.sleep(0.3)
        return await orig_stream(*args, **kwargs)

    crs.sweep, crs.stream_to_memory = slow_sweep, slow_stream
    root, tune = make_tuning(tmp_path, crs)

    async def connect():
        """
        Return the simulated board.

        Returns:
        crs (SimulatedCRS): the board.
        """
        return crs

    win = StreamWindow(connect, tune, preview_s = 0.2,
                       sweep_kwargs = dict(npoints_fine = 60,
                                           npoints_gain = 10))
    wait_for(lambda: win.crs is not None)
    assert not win.cancel_btn.isEnabled()
    win.cancel(ask = False)
    assert not win._cancel.is_set()
    # A calibration cancelled during its first pass
    win.set_box.setCurrentIndex(1)
    reports = []
    win._progress.connect(lambda d, t: reports.append(d))
    win.calibrate()
    assert win.cancel_btn.isEnabled() and not win.cal_btn.isEnabled()
    wait_for(lambda: reports and reports[-1] > 0)
    win.cancel(ask = False)
    assert 'Cancelling' in win.status.text()
    assert not win.cancel_btn.isEnabled()
    wait_for(lambda: not win.worker.busy)
    wait_for(lambda: 'Calibration cancelled' in win.status.text())
    assert dl.calibrations(tune) == [] and win.cal is None
    assert crs.ntones == 0 and win.written == {}
    assert win.cal_btn.isEnabled() and not win.cancel_btn.isEnabled()
    # A full calibration, then the tones; a capture cancelled while
    # the board pauses shows nothing
    win.calibrate()
    wait_for(lambda: win.cal is not None and not win.worker.busy)
    win.write_tones()
    wait_for(lambda: 'written;' in win.status.text() and not win.worker.busy)
    win.capture()
    assert win.cancel_btn.isEnabled()
    win.cancel(ask = False)
    wait_for(lambda: not win.worker.busy)
    wait_for(lambda: 'Capture cancelled' in win.status.text())
    assert win.preview is None and win.capture_btn.isEnabled()
    # A run cancelled while the board pauses: no stream, no record,
    # the tones still on the board for the next one
    win.name_edit.setText('gone')
    win.run()
    assert win.cancel_btn.isEnabled()
    win.cancel(ask = False)
    wait_for(lambda: not win.worker.busy)
    wait_for(lambda: 'Run cancelled' in win.status.text())
    assert win.runs == [] and dl.stream_runs(root) == []
    assert win.runs_list.count() == 0 and win.written != {}
    # Cancelled before or during its stream: no stream under any write
    cal0 = root['tune0/cal0']
    assert not any(k.startswith('ts') for w in cal0.group_keys()
                   if w.startswith('write')
                   for k in cal0[w].group_keys())
    assert win.run_btn.isEnabled() and not win.cancel_btn.isEnabled()
    # Escape is not a shortcut here (a run must not stop by accident)
    win.run()
    win.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress,
                                      QtCore.Qt.Key_Escape,
                                      QtCore.Qt.NoModifier))
    assert not win._cancel.is_set()
    wait_for(lambda: len(win.runs) == 1 and not win.worker.busy)
    assert dl.stream_runs(root)[0]['name'] == 'gone'
    win.close()


@pytest.mark.asyncio
async def test_fres_update_and_stream_batch(tmp_path):
    """
    stream_batch calibrates a set, moving tones to the resonances the
    fine sweep shows within the window (a tone whose update falls
    outside keeps its frequency), writes a chunk and takes the runs;
    a calibration can be reused, of the right set and in frame.
    """
    crs = make_crs()
    await crs.attach()
    root, tune = make_tuning(tmp_path, crs)
    t = dl.load_tones(tune['tones'])
    lw = crs.truth.fr.values / crs.truth.Qr.values
    set1 = np.flatnonzero(t['tone_set'] == 1)
    fres = t['fres'].copy()
    fres[set1] += 0.3 * lw[set1]           # inside the window
    far = set1[0]
    fres[far] = t['fres'][far] + 2. * lw[far]   # outside it
    tune['tones/fres'][:] = fres
    runs = [dict(name = 'a', dec_stage = 6, duration_s = 0.1),
            dict(name = 'b', dec_stage = 6, duration_s = 0.1, notes = 'x')]
    result = await stream_batch(
        crs, tune, 1, runs, fres_update = dict(method = 'spacing',
                                               max_shift = 0.1),
        notes = 'batch', npoints_fine = 60, npoints_gain = 10)
    assert result['calibration'] == 'tune0/cal0'
    assert result['runs'] == [['tune0/cal0/write0/ts0'],
                              ['tune0/cal0/write0/ts1']]
    assert crs.ntones == 0
    assert dl.stream_runs(root)[0].get('tone_chunks') is None
    cal = root['tune0/cal0']
    up = cal.attrs['fres_update']
    assert up == dict(method = 'spacing', max_shift = 0.1,
                      npoints_update = None,
                      n_updated = len(set1) - 1, n_outside = 1)
    np.testing.assert_allclose(cal['fres_sweep'][:], fres[set1])
    got = cal['fres'][:]
    k = int(np.flatnonzero(set1 == far)[0])
    assert got[k] == fres[far]
    step = 5 * lw[set1] / 60
    near = np.delete(np.arange(len(set1)), k)
    assert np.all(np.abs(got[near] - crs.truth.fr.values[set1][near])
                  < 3 * step[near])
    assert dl.stream_runs(root)[1]['notes'] == 'x'
    # Reuse: the right set, in frame; a chunk that does not exist
    result = await stream_batch(crs, tune, 1, runs[:1] and [
        dict(name = 'c', dec_stage = 6, duration_s = 0.1)],
        calibration = 'tune0/cal0', keep_tones = True)
    assert result['runs'] == [['tune0/cal0/write1/ts2']] and crs.ntones
    assert [c['name'] for c in dl.calibrations(tune)] == ['cal0']
    with pytest.raises(ValueError, match = 'not a calibration of tone set'):
        await stream_batch(crs, tune, 0, runs, calibration = 'tune0/cal0')
    with pytest.raises(ValueError, match = 'not a chunk 5'):
        await stream_batch(crs, tune, 1, [dict(
            name = 'd', dec_stage = 6, duration_s = 0.1)],
            calibration = cal, tone_chunks = [5])
    assert [r['name'] for r in dl.stream_runs(root)] == ['a', 'b', 'c']
    result = await stream_batch(crs, tune, 1, [dict(
        name = 'd', dec_stage = 6, duration_s = 0.1)],
        calibration = cal, tone_chunks = [0])
    assert result['runs'] == [['tune0/cal0/write2/ts3']]
    assert dl.stream_runs(root)[3]['tone_chunks'] == [0]
    # Calibrating set 0 moves its NCO: cal0 is out of frame
    await calibrate_tone_set(crs, tune, 0, verbose = False,
                             npoints_fine = 20, npoints_gain = 10)
    with pytest.raises(ValueError, match = 'out of frame'):
        await stream_batch(crs, tune, 1, runs, calibration = 'tune0/cal0')


@pytest.mark.asyncio
async def test_chunked_streams_load_in_sweep_order(tmp_path):
    """
    A chunked write holds only some tones; the pipeline's loaders map the
    calibration sweep's rows to it (``sweep_rows``), with NaN for tones
    not streamed in that write. Unchunked writes load as before.
    """
    from citkid.pipeline.sweep_series import target_sweep_steps
    crs = make_crs()
    await crs.attach()
    root, tune = make_tuning(tmp_path, crs)
    kw = dict(npoints_fine = 20, npoints_gain = 10, verbose = False)
    await stream_tone_sets(crs, tune, 'slow', 0.2, 6, **kw)
    await stream_tone_sets(crs, tune, 'fast', 0.02, 0, **kw)
    # Tone set 1: calibrated as cal1 for the stage-6 run (one write),
    # and again as cal3 for the stage-0 run, in two writes (one per
    # module); the streams are ts0 and ts1 under the writes
    cal = root['tune0/cal3']
    n = cal['fres'].shape[0]
    rows = np.arange(n)
    for sweep_store, w, stream in (('tune0/cal1', 'write0', 'ts0'),
                                   ('tune0/cal3', 'write0', 'ts1'),
                                   ('tune0/cal3', 'write1', 'ts1')):
        steps = {s.name: s for s in target_sweep_steps(
            store = root, group = sweep_store, ts = w, ts_stream = stream)}
        ft = steps['load_ft'].func(rows)
        zt = steps['load_zt'].func(rows)
        streamed = root[f'{sweep_store}/{w}/sweep_rows'][:]
        ok = np.isin(rows, streamed)
        assert np.all(np.isfinite(ft[ok])) and np.all(np.isnan(ft[~ok]))
        assert np.all(np.isfinite(zt[ok])) and np.all(np.isnan(zt[~ok]))
        np.testing.assert_allclose(ft[ok], cal['fres'][:][ok], atol = 100)
        # One row on its own
        assert np.isfinite(steps['load_ft'].func(streamed[:1])).all()
    # The two writes of tone set 1 cover it once
    a = root['tune0/cal3/write0/sweep_rows'][:]
    b = root['tune0/cal3/write1/sweep_rows'][:]
    np.testing.assert_array_equal(np.sort(np.concatenate((a, b))), rows)


@pytest.mark.asyncio
async def test_series_fits_on_stitched_tone_sets(tmp_path):
    """
    The pipeline's series loading and IQ fits work on a power sweep
    stitched over two tone sets, in the same store (as in 3a_tune.py).
    """
    from citkid.crs.procedures import stitched_power_sweep
    from citkid.pipeline.sweep_series import (
        open_series_datasets, run_series_analysis
    )
    crs = make_crs()
    await crs.attach()
    root, tune = make_tuning(tmp_path, crs)
    t = dl.load_tones(tune['tones'])
    ps = dl.require_group(tune, 'power_sweep', 'raw')
    await stitched_power_sweep(
        crs, t['fres'], [-60., -50.], t['qres'], t['res_idxs'],
        t['tone_set'], t['tone_module'],
        tune['crs_config'].attrs['config']['tone_sets'], ps, verbose = False,
        npoints_fine = 200, npoints_gain = 20, npoints_rough = None)
    out = dl.require_group(tune, 'power_fits', 'analysis')
    datasets = open_series_datasets(
        out_root = out, group = 'tune0/power_sweep',
        fres_all = 'resonators0/fres_all', qres_all = 'resonators0/qres_all')
    rows = [0, len(t['fres']) - 1]    # one tone from each set
    assert t['tone_set'][rows[0]] != t['tone_set'][rows[1]]
    runners = run_series_analysis(datasets, 'iq', data_idxs = rows,
                                  verbose = False)
    for ar in runners:
        for r in rows:
            popt = np.asarray(ar.DS.iq_popt[r], dtype = float)
            # The fitted fr is the tone's resonance
            assert abs(popt[0] - crs.truth.fr.values[r]) < \
                0.3 * crs.truth.fr.values[r] / crs.truth.Qr.values[r]


@pytest.mark.asyncio
async def test_calibration_survives_a_restart(tmp_path, monkeypatch):
    """
    A new session on the same board takes over the NCO settings the
    board still has (from the NCO state file), so a saved calibration is
    still in frame and a run uses it; an NCO changed by something else
    in between puts it out of frame.
    """
    monkeypatch.setattr(SimulatedCRS, 'nco_state_dir', str(tmp_path / 'st'))
    board = {}
    rng = np.random.default_rng(0)
    truth = sim.draw_device(rng, **SMALL)
    gain = sim.draw_gain(rng, f_lo = 1e8, f_hi = 5e9)

    def session():
        """
        Start a session on the shared simulated board.

        Returns:
        crs (SimulatedCRS): the attached board.
        """
        crs = SimulatedCRS(truth, gain, module_idxs = (1, 2),
                           global_control = True, board = board)
        return crs

    crs = session()
    await crs.attach()
    assert crs.nco_ids == {}
    root, tune = make_tuning(tmp_path, crs)
    kw = dict(npoints_fine = 40, npoints_gain = 10, verbose = False)
    cal = await calibrate_tone_set(crs, tune, 1, **kw)
    ids = dict(crs.nco_ids)
    assert calibration_in_frame(crs, cal)
    state = util.load_nco_state(util.nco_state_path(crs.serial_number,
                                                    tmp_path / 'st'))
    assert {m: v['id'] for m, v in state.items()} == {
        1: ids[1], 2: ids[2]}
    # Restart: the new session recovers both modules and the calibration
    # is in frame; setting the NCOs again is a no-op and a run uses it
    crs2 = session()
    await crs2.attach()
    assert crs2.nco_ids == ids and crs2.nco_freqs == crs.nco_freqs
    assert calibration_in_frame(crs2, cal)
    assert crs2._seam == crs._seam
    ncos = tune['crs_config'].attrs['config']['tone_sets'][1]
    assert await crs2.set_nco({int(m): f for m, f in ncos.items()}) == []
    said = []
    await stream_tone_sets(crs2, tune, 'r', 0.05, 6, set_idxs = [1],
                           calibrations = {1: cal}, status = said.append,
                           **kw)
    assert not any('out of frame' in m for m in said)
    assert dl.stream_runs(root)[0]['calibration'] == 'tune0/cal0'
    assert [c['name'] for c in dl.calibrations(tune)] == ['cal0']
    # Something else set module 1's NCO (even to the same frequency,
    # here a different one) between sessions: not in frame
    board[1] = (board[1][0] + 1e4, board[1][1])
    crs3 = session()
    await crs3.attach()
    assert sorted(crs3.nco_ids) == [2]
    assert not calibration_in_frame(crs3, cal)
    # Without a state file nothing is recovered
    monkeypatch.setattr(SimulatedCRS, 'nco_state_dir', None)
    crs4 = session()
    await crs4.attach()
    assert crs4.nco_ids == {}


def test_stream_window_adjust_tones(qapp, tmp_path):
    """
    With extra_features the window has the Adjust tones box; Make
    tuning saves a derived tuning and switches to it, and refuses to
    without a name or a change.
    """
    crs = make_crs()
    asyncio.run(crs.attach())
    root, tune = make_tuning(tmp_path, crs)

    async def connect():
        """
        Return the simulated board.

        Returns:
        crs (SimulatedCRS): the board.
        """
        return crs

    win = StreamWindow(connect, tune, preview_s = 0.2,
                       extra_features = True)
    wait_for(lambda: win.crs is not None)
    assert win.extra_features and win.adjust_btn.isEnabled()
    assert win.adjust_tones() is None and 'needs a name' in \
        win.status.text()
    win.adjust_name.setText('quiet')
    assert win.adjust_tones() is None and 'nothing to change' in \
        win.status.text()
    win.adjust_power.setValue(-3.)
    new = win.adjust_tones()
    assert new is not None and new.basename == 'tune1'
    assert win.tune.basename == 'tune1' and 'quiet' in win.windowTitle()
    assert win.tune_box.count() == 2 and win.tune_box.currentData() == \
        'tune1'
    t = dl.load_tones(new['tones'])
    np.testing.assert_allclose(t['ares'], -58.)
    assert win.cal is None and win.cal_box.count() == 0
    # The same name again is refused
    assert win.adjust_tones() is None and 'exists' in \
        win.status.text()
    wait_for(lambda: not win.worker.busy)
    win.close()
    win.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None,
                                             QtCore.QEvent.DeferredDelete)


def test_stream_window_tone_change_keeps_tuning(qapp, tmp_path):
    """
    Choosing another tone for the plots changes nothing else: the
    tuning, the tone set, the calibration and the stages stay.
    """
    crs = make_crs()
    asyncio.run(crs.attach())
    root, tune = make_tuning(tmp_path, crs)
    dl.derive_tuning(root, tune, 'second', power_db = -3.)

    async def connect():
        """
        Return the simulated board.

        Returns:
        crs (SimulatedCRS): the board.
        """
        return crs

    win = StreamWindow(connect, root['tune0'], preview_s = 0.2,
                       extra_features = True)
    wait_for(lambda: win.crs is not None)
    assert win.tune_box.count() == 2
    # Switching tunings keeps the tone set and the resonator shown
    win.set_box.setCurrentIndex(1)
    win.tone_box.setCurrentIndex(1)
    row = win.tone_box.currentData()
    res = int(win.tones['res_idxs'][row])
    win.tune_box.setCurrentIndex(win.tune_box.findData('tune1'))
    assert win.tune.basename == 'tune1'
    assert win.set_box.currentData() == 1
    assert int(win.tones['res_idxs'][win.tone_box.currentData()]) == res
    win.tune_box.setCurrentIndex(win.tune_box.findData('tune0'))
    assert win.set_box.currentData() == 1
    assert int(win.tones['res_idxs'][win.tone_box.currentData()]) == res
    win.tune_box.setCurrentIndex(win.tune_box.findData('tune1'))
    win.set_box.setCurrentIndex(1)
    before = (win.tune.basename, win.tune_box.currentData(),
              win.set_box.currentData(), win.write_dec.value(),
              win.run_dec.value(), win.cal_box.currentIndex())
    for i in range(min(3, win.tone_box.count())):
        win.tone_box.setCurrentIndex(i)
        assert win.tone_box.currentData() is not None
        after = (win.tune.basename, win.tune_box.currentData(),
                 win.set_box.currentData(), win.write_dec.value(),
                 win.run_dec.value(), win.cal_box.currentIndex())
        assert after == before
    wait_for(lambda: not win.worker.busy)
    win.close()
    win.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None,
                                             QtCore.QEvent.DeferredDelete)


@pytest.mark.asyncio
async def test_stream_batch_every_set(tmp_path):
    """
    With tone_set None every set is calibrated and each run streams all
    of them in turn; a name gives each set's sweep its own name, and the
    same name next time reuses them.
    """
    crs = make_crs()
    await crs.attach()
    root, tune = make_tuning(tmp_path, crs)
    runs = [dict(name = 'all', dec_stage = 6, duration_s = 0.1)]
    result = await stream_batch(crs, tune, None, runs,
                                calibration = 'dark', npoints_fine = 40,
                                npoints_gain = 10)
    assert result['calibrations'] == {0: 'tune0/cal0', 1: 'tune0/cal1'}
    assert result['calibration'] == ['tune0/cal0', 'tune0/cal1']
    assert [root[p].attrs['name'] for p in result['calibration']] == \
        ['dark_set0', 'dark_set1']
    assert result['runs'] == [['tune0/cal0/write0/ts0',
                               'tune0/cal1/write0/ts1']]
    runs_made = dl.stream_runs(root)
    assert [r['name'] for r in runs_made] == ['all_set0', 'all_set1']
    assert [r['tone_set'] for r in runs_made] == [0, 1]
    assert [c['name'] for c in dl.calibrations(tune)] == ['cal0', 'cal1']
    # The same name again reuses both sweeps (in frame: the last set's
    # NCOs are the board's, so set 1 is; set 0 is calibrated again)
    result = await stream_batch(crs, tune, [1], [dict(
        name = 'one', dec_stage = 6, duration_s = 0.1)],
        calibration = 'dark_set1')
    assert result['calibration'] == 'tune0/cal1'
    assert [c['name'] for c in dl.calibrations(tune)] == ['cal0', 'cal1']
    assert dl.stream_runs(root)[-1]['name'] == 'one'
    # Without bars the caller's callbacks are used
    seen = []
    result = await stream_batch(crs, tune, [1], [dict(
        name = 'two', dec_stage = 6, duration_s = 0.1)],
        calibration = 'dark_set1', bars = False,
        progress = lambda done, total: seen.append((done, total)),
        status = lambda m: seen.append(m))
    assert result['calibration'] == 'tune0/cal1'
    assert any(isinstance(x, str) for x in seen)
    assert any(isinstance(x, tuple) and x[1] > 0 for x in seen)
