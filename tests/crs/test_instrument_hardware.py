import pytest
import rfmux
import numpy as np 
import zarr 
import os 
import shutil
import re
import time
from citkid.crs.instrument import CRS
from citkid.crs import util
import matplotlib.pyplot as plt 
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for tests

# Every test here needs a CRS board; deselect them with -m "not crs".
# Tests marked loopback also need every module's DAC looped back to its ADC;
# run the rest with -m "crs and not loopback"
pytestmark = pytest.mark.crs

# Loopback |S21| level checks. With short SMA loopback cables, the median
# |S21| between S21_LEVEL_FMIN and S21_LEVEL_FMAX should be near 0 dB. The mean
# over modules is checked tightly to catch unit changes (e.g. a missed factor
# of 4.47 is 13 dB), and each module loosely to catch hardware problems. The
# measured mean is about -3.3 dB (DAC, cable, and ADC front end losses).
S21_LEVEL_FMIN = 50e6
S21_LEVEL_FMAX = 1.5e9
S21_MEAN_LEVEL_TOL_DB = 4.5
S21_LEVEL_TOL_DB = 6

################################################################################
# Fixtures
################################################################################
@pytest.fixture(scope = "module", autouse = True)
def require_hardware(pytestconfig):
    sn = pytestconfig.getoption("--crs_sn")
    if sn is None:
        pytest.skip("No CRS serial number specified (--crs_sn)")

    iface = pytestconfig.getoption("--crs_iface")
    if iface is None:
        pytest.skip("No CRS interface specified (--crs_iface)")

################################################################################
# CRS intitialization function 
################################################################################
def initialize_crs(pytestconfig):
    sn = int(pytestconfig.getoption("--crs_sn"))
    iface = pytestconfig.getoption("--crs_iface")

    crs = CRS(sn, iface)
    return crs

################################################################################
# General hardware interaction tests
################################################################################
@pytest.mark.asyncio
async def test_crs_config(pytestconfig, capsys):
    """ 
    Tests CRS __init__, set_analog_bank, set_clock_source, 
    set_extended_module_bandwidth, and configure_system methods.
    """
    crs = initialize_crs(pytestconfig)
    assert isinstance(crs.d, rfmux.core.schema.CRS)

    ### Test set_analog_bank
    await crs.configure_system(verbose = False)
    for analog_bank_high in [True, False]:
        for full_scale_dbm in [1, 3, 7]:
            await crs.set_analog_bank(analog_bank_high,
                                    full_scale_dbm)
            
            # Check dac scale and default module settings
            bank = range(5, 9) if analog_bank_high else range(1, 5)
            assert sorted(crs.module_cfg) == list(bank)
            for cfg in crs.module_cfg.values():
                assert np.isclose(cfg['full_scale_dbm'], full_scale_dbm,
                                  atol = 0.1)
                assert cfg['adc_attenuation_db'] == 0
                assert cfg['nyquist_zone'] == 1
                assert cfg['cable_length_m'] == 0
                assert cfg['adc_calibration_mode'] == 'AUTO'
                assert cfg['adc_autocal'] is True

    ### Test clock source 
    # should reset to VCXO and raise warning
    with pytest.warns(
        UserWarning,
        match = ("Requested clock source SMA unavailable. "
                "Using VCXO instead.")
    ):
        await crs.set_clock_source("SMA")

    ### set_extended_module_bandwidth
    with pytest.warns(
        UserWarning,
        match = "Extended module bandwidth set"
    ):
        await crs.set_extended_bw(True)

    await crs.set_extended_bw(False)

    ### test configure_system verbose 
    captured = capsys.readouterr() 
    await crs.configure_system(
        clock_source = "VCXO", full_scale_dbm = 7,
        analog_bank_high = False, verbose = False
    )
    captured = capsys.readouterr() 
    assert captured.out == ""
    assert captured.err == ""

    await crs.configure_system(
        clock_source = "VCXO", full_scale_dbm = 7,
        analog_bank_high = False, verbose = True
    )
    captured = capsys.readouterr() 
    msg = "Clock source set: VCXO\n"
    msg += "Decimation set: stage = 6, short = False, modules = []\n"
    msg += "System configured\n" 
    assert captured.out == msg
    assert captured.err == ""

@pytest.mark.asyncio
async def test_nco_tones(pytestconfig, capsys):
    """ 
    Tests CRS set_nco, write_tones, _clear_channels, and disable_module methods.
    """
    ### Initialize board 
    crs = initialize_crs(pytestconfig)
    await crs.configure_system(
        clock_source = "VCXO", full_scale_dbm = 7,
        analog_bank_high = False, verbose = False
    )

    ### set_nco
    # Check first initialization
    nco_freqs = {
        1: 0.5e9,
        2: 0.99e9,
        4: 1.48e9
    }
    nco_freqs0 = nco_freqs.copy()
    await crs.set_nco(nco_freqs)
    # no modification to input
    assert nco_freqs0 == nco_freqs 
    # crs.nco_freqs is measured - should be slightly different from input
    assert nco_freqs != crs.nco_freqs
    # Should have the same keys and values 
    for key, val in nco_freqs.items():
        assert np.isclose(val, crs.nco_freqs[key], 1)
    assert set(nco_freqs.keys()) == set(crs.nco_freqs.keys())
    captured = capsys.readouterr() 
    assert captured.out == (
    "Module 1 NCO is 500.0 MHz\n"
    "Module 2 NCO is 990.0 MHz\n"
    "Module 4 NCO is 1480.0 MHz\n" 
    )
    assert captured.err == ""

    # Check when one is modified 
    nco_freqs = {1: 1e9}
    new_dict = {1: 0.5e9, 2: 0.99e9, 4: 1.48e9}
    await crs.set_nco(nco_freqs, verbose = False)
    assert set(new_dict.keys()) == set(crs.nco_freqs.keys())
    for key, val in new_dict.items():
        assert np.isclose(val, crs.nco_freqs[key], 1)

    # Check when new module is set
    nco_freqs = {3: 1e9}
    new_dict = {3: 1e9, 1: 0.5e9, 2: 0.99e9, 4: 1.48e9}
    await crs.set_nco(nco_freqs, verbose = False)
    assert set(new_dict.keys()) == set(crs.nco_freqs.keys())
    for key, val in new_dict.items():
        assert np.isclose(val, crs.nco_freqs[key], 1)
    captured = capsys.readouterr() 
    assert captured.out == ""
    assert captured.err == ""

    ### write_tones, _clear_channels, disable_module 
    await crs.disable_modules([1, 2, 3, 4])

    # Try to set without NCOs set

    # Needs to be slightly narrower than 250 MHz because 
    # NCO will be slightly off from what is set
    fres = np.linspace(751e6, 1249e6, 900)
    ares = np.ones(fres.shape, dtype = np.float64) * -55
    with pytest.raises(RuntimeError):
        await crs.write_tones(fres, ares)

    # set on one module with NCOs set 
    await crs.set_nco({1: 1e9}, verbose = False) 
    await crs.write_tones(fres, ares)
    await validate_ch_maps(crs)

    # Confirm validate_ch_maps fails with wrong fres_map
    crs.fres_map = {1: np.flip(fres)} 
    with pytest.raises(AssertionError):
        await validate_ch_maps(crs)

    # Two modules
    fres = np.linspace(751e6, 1249e6, 900)
    ares = np.random.choice([-55., -50., -60.], 
                    fres.shape)
    await crs.set_nco({2: 1.49e9}, verbose = False) 
    await crs.write_tones(fres, ares)
    await validate_ch_maps(crs) 
    # clear module 1 
    await crs._clear_channels([1])
    await validate_ch_maps(crs) 
    assert 1 not in crs.fres_map.keys()
    # re-write tones 
    await crs.write_tones(fres, ares) 
    assert len(crs.fres_map[1]) > 0 
    # reset module 1 NCO: should clear tones 
    await crs.set_nco({1: 1e9}, verbose = False)
    await validate_ch_maps(crs) 
    assert 1 not in crs.fres_map.keys()
    assert len(crs.fres_map[2]) > 0
    # disable module 2 
    await crs.disable_modules([2]) 
    await validate_ch_maps(crs) 
    assert list(crs.nco_freqs.keys()) == [1]
    assert 2 not in crs.fres_map.keys()

    # Check custom ch map 
    await crs.set_nco({1: 1e9, 2: 1e9}, verbose = False)
    fres = np.array([1e9, 1.2e9]) 
    ares = np.array([-55, -50]) 
    await crs.write_tones(fres, ares)
    await validate_ch_maps(crs) 
    assert len(crs.fres_map[1]) == 2 
    assert len(crs.fres_map[2]) == 0

    ch_map = {1: [1], 2: [0]}
    await crs.write_tones(fres, ares, ch_map = ch_map)
    await validate_ch_maps(crs) 
    assert np.allclose(crs.fres_map[1], [1.2e9], 
                    atol = 1e-3)
    assert np.allclose(crs.fres_map[2], [1e9], 
                    atol = 1e-3)
    assert np.allclose(crs.ares_map[1], [-50.], 
                    atol = 1e-3)
    assert np.allclose(crs.ares_map[2], [-55], 
                    atol = 1e-3)

    # allow_missing 
    await crs.disable_modules([1, 2, 3, 4])
    await crs.set_nco({1: 1e9}, verbose = False)
    fres = np.array([1e9, 2e9]) 
    ares = np.array([-55, -50]) 

    msg = "Tones must be within 250 MHz of an NCO frequency."
    msg_w = msg + " Ignoring 1 tone(s)."
    with pytest.raises(ValueError, match = re.escape(msg)):
        await crs.write_tones(fres, ares)
    with pytest.warns(UserWarning, match = re.escape(msg_w)):
        await crs.write_tones(fres, ares, 
                            allow_missing = True)
    await validate_ch_maps(crs) 
    assert len(crs.fres_map[1]) == 1 

@pytest.mark.asyncio 
async def test_decimation_placeholder():
    """ Placeholder for future decimation tests. """
    pass

@pytest.mark.asyncio
async def test_sweep(pytestconfig, monkeypatch):
    """ tests CRS sweep method """
    ### Test verbose and basic functionality
    crs = initialize_crs(pytestconfig) 
    await crs.configure_system(
        clock_source = "VCXO", full_scale_dbm = 7,
        analog_bank_high = False, verbose = False
    )

    # Initialize NCOs: two modules
    nco_freqs = {
        1: 0.5e9,
        2: 0.9e9,
    }
    await crs.set_nco(nco_freqs, verbose = False) 
    
    # Patch the tqdm symbol imported in citkid.crs.instrument
    spy = TqdmSpy() 
    monkeypatch.setattr("citkid.crs.instrument.tqdm", spy)
    fres = np.linspace(260e6, 1140e6, 500)
    ares = np.ones(fres.shape, dtype = np.float64) * -55
    
    nsamps = 10
    npoints = 10
    span = 100e3
    frequencies = np.linspace(fres + span / 2, fres - span / 2, npoints).T
    await validate_ch_maps(crs)
    f, z = await crs.sweep(
        frequencies, 
        ares, 
        nsamps = nsamps,
        allow_missing = False,
        verbose = True,
        pbar_description = "test desc"
        )
    await validate_ch_maps(crs)
    # Check that tqdm was called
    assert len(spy.calls) == 2 # one for each module
    _, kwargs1, stub1 = spy.calls[0]
    _, kwargs2, stub2 = spy.calls[1]
    assert kwargs1["total"] == npoints
    assert kwargs2["total"] == npoints
    assert kwargs1["leave"] is False
    assert kwargs2["leave"] is False
    assert stub1.desc == "test desc"
    assert stub2.desc == "test desc"
    # Check that output shapes and values are correct 
    assert f.dtype == np.float64 
    assert np.allclose(f, frequencies, atol = 1) 
    assert z.dtype == np.complex128
    assert z.shape == (len(fres), npoints)

    ### Custom channel map 
    # Initialize NCOs: two modules
    nco_freqs = {
        3: 1e9,
        4: 1e9,
    }
    await crs.set_nco(nco_freqs, verbose = False) 

    fres = np.array([1.1e9, 0.9e9])
    ares = np.ones(fres.shape, dtype = np.float64) * -55
    ch_map = {3: [0], 4: [1]}
    nsamps = 10
    npoints = 10
    span = 100e3
    frequencies = np.linspace(fres + span / 2, fres - span / 2, npoints).T
    await validate_ch_maps(crs)
    f, z = await crs.sweep(
        frequencies, 
        ares, 
        nsamps = nsamps,
        ch_map = ch_map,
        allow_missing = False,
        verbose = False
        )
    await validate_ch_maps(crs)
    assert len(crs.fres_map[3]) == 0 
    assert len(crs.fres_map[4]) == 0
    assert crs.fres_map.get(1) is None
    assert crs.fres_map.get(2) is None
    assert f.dtype == np.float64
    assert np.allclose(f, frequencies, atol = 1)
    assert z.dtype == np.complex128
    assert z.shape == (len(fres), npoints) 

    ### missing channels 
    nco_freqs = {
        1: 1e9,
        2: 1e9,
        3: 1e9, 
        4: 1e9
    }
    await crs.set_nco(nco_freqs, verbose = False)

    fres = np.array([1e9, 2e9])
    ares = np.ones(fres.shape, dtype = np.float64) * -55
     
    nsamps = 10
    npoints = 10
    span = 100e3
    frequencies = np.linspace(fres + span / 2, fres - span / 2, npoints).T

    msg = "Tones must be within 250 MHz of an NCO frequency."
    msg_w = msg + " Proceeding with 1 missing channel(s)."
    await validate_ch_maps(crs)
    with pytest.raises(ValueError, match = re.escape(msg)):
        f, z = await crs.sweep(
            frequencies, 
            ares, 
            nsamps = nsamps,
            allow_missing = False,
        verbose = False
        )
    await validate_ch_maps(crs)
    with pytest.warns(UserWarning, match = re.escape(msg_w)):
        f, z = await crs.sweep(
            frequencies, 
            ares, 
            nsamps = nsamps,
            allow_missing = True,
            verbose = False
        )
    await validate_ch_maps(crs)

    assert f.dtype == np.float64
    assert np.allclose(f[0], frequencies[0], atol = 1)
    assert np.all(np.isnan(f[1]))
    assert z.dtype == np.complex128
    assert np.all(np.isfinite(z[0])) 
    assert np.all(np.isnan(z[1]))

    ### ch_map with missing channels 
    nco_freqs = {
        1: 1e9,
        2: 1e9,
        3: 1e9,
        4: 1e9,
    }
    await validate_ch_maps(crs)
    await crs.set_nco(nco_freqs, verbose = False) 
    await validate_ch_maps(crs)
    fres = np.array([1.1e9, 0.9e9])
    ares = np.ones(fres.shape, dtype = np.float64) * -55
    ch_map = {3: [1]}  # missing channel 0
    nsamps = 10
    npoints = 10
    span = 100e3
    frequencies = np.linspace(fres + span / 2, fres - span / 2, npoints).T
    await validate_ch_maps(crs)
    with pytest.warns(UserWarning, match = re.escape(msg_w)):
        f, z = await crs.sweep(
            frequencies, 
            ares, 
            nsamps = nsamps,
            ch_map = ch_map,
            allow_missing = True,
            verbose = False
            )
    await validate_ch_maps(crs)
    assert len(crs.fres_map[3]) == 0
    assert crs.fres_map.get(1) is None
    assert crs.fres_map.get(2) is None
    assert crs.fres_map.get(4) is None
    assert f.dtype == np.float64
    assert np.allclose(f[1], frequencies[1], atol = 1)
    assert np.all(np.isnan(f[0]))
    assert z.dtype == np.complex128
    assert z.shape == (len(fres), npoints) 
    assert np.all(np.isfinite(z[1]))
    assert np.all(np.isnan(z[0]))

@pytest.mark.asyncio
@pytest.mark.loopback
@pytest.mark.parametrize("mode", ['direct', 'tmp', 'memory'])
async def test_stream(pytestconfig, monkeypatch, tmp_path, mode):
    """
    Tests whether streaming executes properly, and if the amplitue and phase
    matches sweep (just for a couple modules), streaming directly to Zarr,
    through a temporary Zarr store, and to memory.
    """
    ### Initialize board 
    crs = initialize_crs(pytestconfig)
    await crs.configure_system(
        clock_source = "VCXO", full_scale_dbm = 7,
        analog_bank_high = True, verbose = False
    )

    ### set_nco
    await crs.set_nco({5: 1e9, 6: 2e9})

    fres = np.array([0.9e9, 1e9, 1.1e9, 1.9e9, 2.0e9, 2.1e9])
    ares = np.array([-55, -55, -50, -50, -55, -50], dtype = np.float64)

    root = zarr.open(os.path.join(tmp_path, 'data.zarr'), mode = 'a')
    grp = root.require_group('sample_0')
    tmp_directory = os.path.join(tmp_path, 'tmp')

    spy = TqdmSpy()
    monkeypatch.setattr("citkid.util.tqdm", spy)
    if mode == 'memory':
        await crs.write_tones_for_stream(fres, ares)
        try:
            zt = await crs.stream_to_memory(4, 4, verbose = True)
        finally:
            await crs.clear_tones()
    else:
        await crs.capture_ts(
            fres = fres,
            ares = ares,
            ts_duration_s = 4,
            dec_stage = 4,
            grp = grp,
            tmp_directory = tmp_directory if mode == 'tmp' else None,
            verbose = True
        )
    _, zsweep = await crs.sweep_span(
        fres, ares, 1e3, 1, 100, 
        allow_missing = False, center_fres = True, downward = True,
        log = False, verbose = False
    )
    assert len(spy.calls) == 1 # one for each module
    _, kwargs1, stub1 = spy.calls[0]
    assert kwargs1["leave"] is False
    assert stub1.desc == "Streaming"

    # Check output 
    dt = 1 / util.get_sample_freq(4)
    if mode == 'memory':
        assert zt.dtype == np.complex128
        assert zt.shape[0] == len(fres)
        z = zt
    else:
        counts_to_s21 = grp['counts_to_s21']
        assert np.isclose(float(grp['dt'][...]), dt)
        z = grp['z']
        assert counts_to_s21.shape == (len(fres),)
        assert z.shape[0] == 2
        assert z.shape[1] == len(fres)
        z = z[0, :, :] + 1j * z[1, :, :]
        z *= np.array(counts_to_s21)[:, np.newaxis]
    assert z.shape[1] == int(4 / dt)
    if mode == 'tmp':
        # The temporary store is deleted after copying
        assert os.listdir(tmp_directory) == []

    # Check that sweep matches stream 
    z_avg = np.mean(z, axis = 1) 
    zsweep = zsweep[:, 0]

    # Absolute level: loopback S21 should be near 0 dB for the sweep and the
    # stream. Catches unit changes in rfmux.
    for zi, name in [(zsweep, 'sweep'), (z_avg, f'stream ({mode})')]:
        level_db = np.median(20 * np.log10(np.abs(zi)))
        assert abs(level_db) < S21_LEVEL_TOL_DB, (
            f"{name} median |S21| = {level_db:.2f} dB is not within "
            f"{S21_LEVEL_TOL_DB} dB of 0 dB"
        )

    abs_tol = 5e-2
    abs_diff = np.abs(zsweep - z_avg)
    flat_idx = np.nanargmax(abs_diff)
    max_idx = np.unravel_index(flat_idx, abs_diff.shape)
    max_abs = abs_diff.ravel()[flat_idx]
    if max_abs > abs_tol:
        zs_val = zsweep.ravel()[flat_idx]
        za_val = z_avg.ravel()[flat_idx]
        raise AssertionError(
            "Max absolute diff exceeds tolerance: "
            f"idx = {max_idx}, zsweep = {zs_val}, z_avg = {za_val}, "
            f"abs_diff = {max_abs} (tol = {abs_tol})"
        )

################################################################################
# Loopback tests 
################################################################################
@pytest.mark.asyncio 
@pytest.mark.loopback
async def test_loopback(pytestconfig, tmp_path):
    """ Placeholder for future loopback tests. 
    Tests all CRS modules in loopback mode across the first and second Nyquist 
    zones. Ensures that loopback profile is within 5 dB of specifications. 
    Ensures that streaming matches loopback values.
    """
    # raise NotImplementedError("Need to add phase to loopback test plots.")
    ### Initialize board 
    t0 = time.perf_counter()
    crs = initialize_crs(pytestconfig)
    init_s = time.perf_counter() - t0
    full_scale_dbm = 7
    t0 = time.perf_counter()
    await crs.configure_system(
        clock_source = "VCXO", full_scale_dbm = full_scale_dbm,
        analog_bank_high = False, verbose = False
    )
    configure_s = time.perf_counter() - t0

    # Setup sweep parameters
    ncos = [0.25, 0.75, 1.25, 1.75, 2.25, 
        2.75, 3.25, 3.75, 4.25, 4.75] 
    ncos = np.array(ncos, dtype = np.float64) * 1e9 
    amplitude = -50 
    npoints = 1 
    nsamps = 10

    data = {} 
    data_ts = {}
    tmp_directory = 'tmp/'
    zarr_path = os.path.join(tmp_directory, 'tmp_zarr.zarr')
    root = zarr.open(zarr_path, mode = 'a')
    run_idx = 0
    ts_path = None # For error handling
    timing_rows = []
    timing_globals = {}
    try:
        for analog_bank_high in [False, True]:
            await crs.set_analog_bank(analog_bank_high,
                                        full_scale_dbm)
            for nco in ncos:
                if analog_bank_high:
                    all_modules = range(5, 9)  
                else:
                    all_modules = range(1, 5)
                await crs.set_nco(
                    {idx: nco for idx in all_modules},
                    verbose = False
                )
                
                # Create fres and ares arrays -> same as sweep_full, 
                # but with custom channel map since all NCOs are the 
                # same
                tone_bw = crs.bw / 1024 + 200
                # spacing = tone_bw / npoints
                fres = np.concatenate(
                    [np.linspace(nco - crs.bw / 2 + 10 + tone_bw,
                                nco + crs.bw / 2 - 10 - tone_bw,
                                1024) 
                    for nco in crs.nco_freqs.values()]
                )
                ares = amplitude * np.ones(len(fres))
                
                ch_map = {}
                offset = min(all_modules)
                for idx in all_modules:
                    ch_map[idx] = list(
                        range((idx - offset) * 1024, 
                            (idx - offset) * 1024 + 1024)
                    )
                ch_map0 = ch_map.copy()
                # Sweep
                t0 = time.perf_counter()
                f, z = await crs.sweep_span(
                    fres, ares, tone_bw, npoints, nsamps, 
                    ch_map = ch_map, allow_missing = False, 
                    center_fres = True, downward = True, 
                    verbose = False, log = True
                    )
                sweep_span_s = time.perf_counter() - t0
                subdata = {k: [f[v].flatten(), z[v].flatten()] 
                        for k, v in ch_map.items()
                        }
                # Append to data
                for idx in subdata:
                    if idx in data:
                        for i in range(2):
                            data[idx][i] = np.concatenate(
                                [data[idx][i], subdata[idx][i]]
                            )
                    else:
                        data[idx] = subdata[idx]
                # Take short ts 
                ts_duration_s = 0.2 
                dec_stage = 5 
                grp = root.require_group(f'run_{run_idx:d}')
                run_idx += 1
                ts_path = os.path.join(tmp_directory, 'stream_tmp/') 
                os.makedirs(ts_path, exist_ok = True)

                # ch_map sanity check 
                for k, v in ch_map0.items():
                    assert k in ch_map
                    assert np.array_equal(v, ch_map[k])

                t0 = time.perf_counter()
                await crs.capture_ts(
                    fres,
                    ares, 
                    ts_duration_s,
                    dec_stage,
                    grp,
                    ch_map = ch_map,
                    allow_missing = False,
                    tmp_directory = ts_path,
                    verbose = False
                )
                capture_ts_s = time.perf_counter() - t0
                if not timing_globals:
                    timing_globals = {
                        "ts_duration_s": ts_duration_s,
                        "dec_stage": dec_stage,
                        "sweep_npoints": npoints,
                        "sweep_nsamps": nsamps,
                    }
                timing_rows.append(
                    {
                        "analog_bank_high": analog_bank_high,
                        "nco_MHz": int(round(nco / 1e6)),
                        "sweep_span_s": sweep_span_s,
                        "capture_ts_s": capture_ts_s,
                    }
                )

                # Import ts and append to ts_data
                z = np.array(grp['z'], dtype = np.float64)
                s = np.array(grp['counts_to_s21'])
                z *= s[np.newaxis, :, np.newaxis]
                z = z[0] + 1j * z[1]
                for k, chs in ch_map.items():
                    if k in data_ts:
                        data_ts[k][0] = np.concatenate(
                            [data_ts[k][0], fres[chs]]
                        )
                        data_ts[k][1].extend(z[chs])
                    else:
                        data_ts[k] = [fres[chs], 
                                    [zi for zi in z[chs]]]

        # Plot loopback profiles
        fig, axs = plt.subplots(
            2, 4, figsize = [16, 8], 
            sharey = True, sharex = True, layout = 'tight'
        ) 
        for ax in axs[-1, :]:
            ax.set(xlabel = 'Frequency (GHz)')
        for ax in axs[:, 0]:
            ax.set(ylabel = r'$|S_{21}|$ (dBc)')

        ax2_ref = None
        c = plt.cm.cividis(0.0)
        c2 = plt.cm.cividis(0.5)
        for (module_idx, (fi, zi)), ax in zip(
            data.items(), axs.flatten()
        ):
            ax2 = ax.twinx()
            if ax2_ref is None:
                ax2_ref = ax2
            else:
                ax2.sharey(ax2_ref)
            ax2.set(ylabel = 'Phase (rad)')
            ax2.tick_params(axis = 'y', which = 'both',
                            right = True, labelright = True)

            mask = (fi > 50e6)
            fi, zi = fi[mask], zi[mask] 
            mask = fi < 2.4e9
            dB = 20 * np.log10(np.abs(zi[mask])) 
            phase = np.unwrap(np.angle(zi[mask]))
            # Fit line to phase
            ax.plot(fi[mask] / 1e9, dB, 
                    color = c, aa = False)
            ax2.plot(fi[mask] / 1e9, phase,
                    color = c2, aa = False)
            mask = fi > 2.6e9
            dB = 20 * np.log10(np.abs(zi[mask])) 
            phase = np.unwrap(np.angle(zi[mask]))
            ax.plot(fi[mask] / 1e9, dB, 
                    color = c, aa = False, label = r"$|S_{21}|$")
            ax.plot([], [],
                    color = c2, aa = False, label = r"Phase")
            ax2.plot(fi[mask] / 1e9, phase, 
                    color = c2, aa = False)
            ax.set(title = f'Module: {module_idx:d}')
        axs[0, 0].legend(loc = 'lower left')
        # Save figure for reference regardless of test outcome
        artifact_dir = pytestconfig.rootpath / 'crs_test_data'
        artifact_dir.mkdir(parents = True, exist_ok = True)
        fig_paths = [
            tmp_path / 'loopback_profile.png',
            artifact_dir / 'loopback_profile.png'
        ]
        for fig_path in fig_paths:
            fig.savefig(fig_path, dpi = 150)

        status_paths = [
            tmp_path / 'loopback_profile_status.txt',
            artifact_dir / 'loopback_profile_status.txt'
        ]
        # Median loopback |S21| at low frequencies in the first Nyquist zone
        levels_db = {
            module_idx: np.median(20 * np.log10(np.abs(
                zi[(fi > S21_LEVEL_FMIN) & (fi < S21_LEVEL_FMAX)]
            )))
            for module_idx, (fi, zi) in data.items()
        }
        mean_level_db = np.mean(list(levels_db.values()))
        level_lines = [
            f"S21 level ({S21_LEVEL_FMIN / 1e9:g} - {S21_LEVEL_FMAX / 1e9:g} "
            f"GHz median): mean = {mean_level_db:.2f} dB "
            f"(tol = {S21_MEAN_LEVEL_TOL_DB} dB), per module tol = "
            f"{S21_LEVEL_TOL_DB} dB"
        ] + [f"Module {mi}: S21 level = {lvl:.2f} dB"
             for mi, lvl in levels_db.items()]
        results = []
        try:
            # Confirms that streamed noise matches IQ to within abs_tol
            abs_tol = 5e-2
            max_abs_overall = -np.inf
            max_abs_module = None
            max_abs_idx = None
            # Compare every module before raising, so that the status file
            # reports all of them
            failures = []
            for module_idx, (_, zsweep) in data.items():
                zt = data_ts[module_idx][1] 
                z_avg = np.array([np.mean(zi) for zi in zt])
                abs_diff = np.abs(zsweep - z_avg)
                flat_idx = np.nanargmax(abs_diff)
                max_idx = np.unravel_index(flat_idx, abs_diff.shape)
                max_abs = abs_diff.ravel()[flat_idx]
                mean_abs = np.nanmean(abs_diff)
                sweep_vals = zsweep
                if "nsamples_ts" not in timing_globals:
                    timing_globals["nsamples_ts"] = abs_diff.size
                results.append(
                    {
                        "module_idx": module_idx,
                        "max_abs": max_abs,
                        "max_idx": max_idx,
                        "mean_abs": mean_abs,
                        "sweep_vals": sweep_vals,
                    }
                )
                if max_abs > max_abs_overall:
                    max_abs_overall = max_abs
                    max_abs_module = module_idx
                    max_abs_idx = max_idx
                if max_abs > abs_tol:
                    zs_val = zsweep.ravel()[flat_idx]
                    za_val = z_avg.ravel()[flat_idx]
                    failures.append(
                        f"module {module_idx}: idx = {max_idx}, "
                        f"zsweep = {zs_val}, z_avg = {za_val}, "
                        f"abs_diff = {max_abs}"
                    )
            if failures:
                raise AssertionError(
                    f"Max absolute diff exceeds tolerance ({abs_tol}): "
                    + "; ".join(failures)
                )

            # Checked after the stream comparison, so that the comparison
            # runs even if a module is not in loopback.
            # Absolute level: loopback S21 should be near 0 dB. The mean over
            # modules catches unit changes in rfmux, and each module catches
            # hardware problems.
            if abs(mean_level_db) > S21_MEAN_LEVEL_TOL_DB:
                raise AssertionError(
                    f"Mean loopback |S21| level {mean_level_db:.2f} dB is not "
                    f"within {S21_MEAN_LEVEL_TOL_DB} dB of 0 dB"
                )
            for mi, lvl in levels_db.items():
                if abs(lvl) > S21_LEVEL_TOL_DB:
                    raise AssertionError(
                        f"Module {mi} loopback |S21| level {lvl:.2f} dB is "
                        f"not within {S21_LEVEL_TOL_DB} dB of 0 dB"
                    )
            lines = ["PASS"] + level_lines
            lines.append(
                f"init_s = {init_s:.3f} configure_s = {configure_s:.3f}"
            )
            if timing_globals:
                lines.append(
                    "ts_duration_s = {ts_duration_s} dec_stage = {dec_stage} "
                    "sweep_npoints = {sweep_npoints} "
                    "sweep_nsamps = {sweep_nsamps} "
                    "nsamples_ts = {nsamples_ts}"
                    .format(**timing_globals)
                )
            for row in timing_rows:
                lines.append(
                    "Timing (bank_high = {analog_bank_high}, "
                    "nco_MHz = {nco_MHz}): "
                    "sweep_span_s = {sweep_span_s:.3f} "
                    "capture_ts_s = {capture_ts_s:.3f}".format(**row)
                )
            lines.append("")
            lines.append("Timestream vs sweep absolute differences")
            lines.append(f"abs_tol = {abs_tol:.6f}")
            max_rel_overall = None
            if max_abs_module is not None:
                for result in results:
                    if result["module_idx"] == max_abs_module:
                        sweep_at_max_overall = (
                            result["sweep_vals"][max_abs_idx]
                        )
                        sweep_abs_overall = np.abs(sweep_at_max_overall)
                        if sweep_abs_overall > 0:
                            max_rel_overall = (
                                max_abs_overall / sweep_abs_overall
                            )
                        break
            max_abs_line = (
                f"max_abs_overall = {max_abs_overall:.6f} "
                f"(module = {max_abs_module}, idx = {max_abs_idx})"
            )
            lines.append(max_abs_line)
            if max_rel_overall is not None:
                lines.append(f"max_rel_overall = {max_rel_overall:.6f}")
            for result in results:
                sweep_at_max = result["sweep_vals"][result["max_idx"]]
                sweep_at_max_str = (
                    f"{sweep_at_max.real:.6f}"
                    f"{sweep_at_max.imag:+.6f}j"
                )
                lines.append(
                    "Module {module_idx}: max_abs = {max_abs:.6f}, "
                    "mean_abs = {mean_abs:.6f}, "
                    "sweep_at_max = {sweep_at_max}".
                    format(**result, sweep_at_max = sweep_at_max_str)
                )
            status_text = "\n".join(lines) + "\n"
            for status_path in status_paths:
                status_path.write_text(status_text)
        except AssertionError as exc:
            lines = [f"FAIL: {exc}"] + level_lines
            if results:
                lines.append(
                    f"init_s = {init_s:.3f} configure_s = {configure_s:.3f}"
                )
                if timing_globals:
                    lines.append(
                        "ts_duration_s = {ts_duration_s} "
                        "dec_stage = {dec_stage} "
                        "sweep_npoints = {sweep_npoints} "
                        "sweep_nsamps = {sweep_nsamps} "
                        "nsamples_ts = {nsamples_ts}"
                        .format(**timing_globals)
                    )
                for row in timing_rows:
                    lines.append(
                        "Timing (bank_high = {analog_bank_high}, "
                        "nco_MHz = {nco_MHz}): "
                        "sweep_span_s = {sweep_span_s:.3f} "
                        "capture_ts_s = {capture_ts_s:.3f}".format(**row)
                    )
                lines.append("")
                lines.append("Timestream vs sweep absolute differences")
                lines.append(f"abs_tol = {abs_tol:.6f}")
                max_rel_overall = None
                if max_abs_module is not None:
                    for result in results:
                        if result["module_idx"] == max_abs_module:
                            sweep_at_max_overall = (
                                result["sweep_vals"][max_abs_idx]
                            )
                            sweep_abs_overall = np.abs(sweep_at_max_overall)
                            if sweep_abs_overall > 0:
                                max_rel_overall = (
                                    max_abs_overall / sweep_abs_overall
                                )
                            break
                max_abs_line = (
                    f"max_abs_overall = {max_abs_overall:.6f} "
                    f"(module = {max_abs_module}, idx = {max_abs_idx})"
                )
                lines.append(max_abs_line)
                if max_rel_overall is not None:
                    lines.append(f"max_rel_overall = {max_rel_overall:.6f}")
                for result in results:
                    sweep_at_max = result["sweep_vals"][result["max_idx"]]
                    sweep_at_max_str = (
                        f"{sweep_at_max.real:.6f}"
                        f"{sweep_at_max.imag:+.6f}j"
                    )
                    lines.append(
                        "Module {module_idx}: max_abs = {max_abs:.6f}, "
                        "mean_abs = {mean_abs:.6f}, "
                        "sweep_at_max = {sweep_at_max}".
                        format(**result, sweep_at_max = sweep_at_max_str)
                    )
            status_text = "\n".join(lines) + "\n"
            for status_path in status_paths:
                status_path.write_text(status_text)
            raise
    finally:
        if os.path.exists(zarr_path):
            shutil.rmtree(zarr_path, ignore_errors = True)
        if ts_path is not None and os.path.exists(ts_path):
            shutil.rmtree(ts_path, ignore_errors = True)

@pytest.mark.asyncio
@pytest.mark.loopback
async def test_s21_vs_ntones(pytestconfig, tmp_path):
    """
    Tests that the S21 measured at a few probe frequencies on every module
    does not depend on the number of tones written to the module. Each
    module has 4 probe tones, plus filler tones spread across the module
    bandwidth up to 1024 total tones.

    To separate drift from a dependence on the number of tones, the larger
    numbers of tones are measured in shuffled order, with a probe-only
    reference measurement before and after each one. Each measurement is
    compared to the mean of the two references around it. Drift of the
    references is plotted and reported, but not checked.
    """
    ### Initialize board
    crs = initialize_crs(pytestconfig)
    full_scale_dbm = 7
    await crs.configure_system(
        clock_source = "VCXO", full_scale_dbm = full_scale_dbm,
        analog_bank_high = False, verbose = False
    )

    # Measurement parameters. A different NCO on each module of a bank
    # covers more of the first Nyquist zone.
    ncos = np.array([0.5, 1.0, 1.5, 2.0], dtype = np.float64) * 1e9
    probe_offsets = np.array([-180.3, -60.7, 60.1, 180.9]) * 1e6
    ntones_list = [16, 64, 256, 1024] # reference has only the probe tones
    amplitude = -50
    nsamps = 100
    rtol = 0.15 # max |z - z_ref| / |z_ref|
    min_separation = 50e3 # min filler-probe separation in Hz
    nprobe = len(probe_offsets)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(ntones_list))
    # Reference, then each number of tones followed by a reference
    sequence = [nprobe]
    for ntones_idx in order:
        sequence += [ntones_list[ntones_idx], nprobe]

    # data[module_idx] = [probe frequencies, times (s),
    #                     z (nprobe X len(sequence))]
    data = {}
    t0 = time.perf_counter()
    for analog_bank_high in [False, True]:
        await crs.set_analog_bank(analog_bank_high, full_scale_dbm)
        all_modules = list(range(5, 9) if analog_bank_high else range(1, 5))
        await crs.set_nco(dict(zip(all_modules, ncos)), verbose = False)
        for module_idx in all_modules:
            nco = crs.nco_freqs[module_idx]
            data[module_idx] = [nco + probe_offsets,
                                np.full(len(sequence), np.nan),
                                np.full((nprobe, len(sequence)), np.nan,
                                        dtype = np.complex128)]

        for seq_idx, ntones in enumerate(sequence):
            # Probe tones first on each module, then filler tones
            fres, ch_map = [], {}
            for module_idx in all_modules:
                nco = crs.nco_freqs[module_idx]
                margin = 10e6
                filler = np.linspace(nco - crs.bw / 2 + margin,
                                     nco + crs.bw / 2 - margin,
                                     ntones - nprobe)
                probes = data[module_idx][0]
                for probe in probes:
                    filler[np.abs(filler - probe) < min_separation] += \
                        2 * min_separation
                ch_map[module_idx] = list(range(len(fres),
                                                len(fres) + ntones))
                fres.extend(probes)
                fres.extend(filler)
            fres = np.array(fres, dtype = np.float64)
            ares = amplitude * np.ones(len(fres))

            f, z = await crs.sweep(
                fres[:, np.newaxis], ares, nsamps, ch_map = ch_map,
                allow_missing = False, verbose = False
            )
            t = time.perf_counter() - t0
            assert np.allclose(f[:, 0], fres, atol = 100)
            for module_idx, chs in ch_map.items():
                data[module_idx][1][seq_idx] = t
                data[module_idx][2][:, seq_idx] = z[chs[:nprobe], 0]

    # Ratio of each number of tones to the mean of the references around it,
    # in the order of ntones_list, and of each reference to the first one
    ratios, ref_ratios = {}, {}
    for module_idx, (_, _, z) in data.items():
        z_ref = z[:, ::2]
        ratio = z[:, 1::2] / (0.5 * (z_ref[:, :-1] + z_ref[:, 1:]))
        ratios[module_idx] = ratio[:, np.argsort(order)]
        ref_ratios[module_idx] = z_ref / z_ref[:, :1]
    deviations = {mi: np.abs(r - 1) for mi, r in ratios.items()}
    drifts = {mi: np.abs(r - 1) for mi, r in ref_ratios.items()}

    ### Plot magnitude and phase change vs number of tones and reference drift
    artifact_dir = pytestconfig.rootpath / 'crs_test_data'
    artifact_dir.mkdir(parents = True, exist_ok = True)
    colors = plt.cm.cividis(np.linspace(0, 0.9, nprobe))
    for name, xlabel, xscale in [
        ('s21_vs_ntones', 'Number of tones per module', 'log'),
        ('s21_ref_drift', 'Time (s)', 'linear')
    ]:
        fig, axs = plt.subplots(
            4, 4, figsize = [16, 12], sharex = True, layout = 'tight'
        )
        for i, (module_idx, (fprobe, t, _)) in enumerate(data.items()):
            ax_db = axs[2 * (i // 4), i % 4]
            ax_ph = axs[2 * (i // 4) + 1, i % 4]
            if name == 's21_vs_ntones':
                x, r = ntones_list, ratios[module_idx]
            else:
                x, r = t[::2] - t[0], ref_ratios[module_idx]
            ddb = 20 * np.log10(np.abs(r))
            dph = np.degrees(np.angle(r))
            for fi, ddbi, dphi, c in zip(fprobe, ddb, dph, colors):
                ax_db.plot(x, ddbi, 'o-', color = c,
                           label = f'{fi / 1e9:.4f} GHz')
                ax_ph.plot(x, dphi, 'o-', color = c)
            ax_db.axhline(0, color = 'k', lw = 0.5)
            ax_ph.axhline(0, color = 'k', lw = 0.5)
            ax_db.set(title = f'Module: {module_idx:d}', xscale = xscale)
            ax_db.legend(loc = 'best', fontsize = 'small')
            ax_ph.set(xscale = xscale)
        for ax in axs[::2, 0]:
            ax.set(ylabel = r'$\Delta |S_{21}|$ (dB)')
        for ax in axs[1::2, 0]:
            ax.set(ylabel = r'$\Delta$ Phase (deg)')
        for ax in axs[-1, :]:
            ax.set(xlabel = xlabel)
        fname = f'{name}.png'
        for fig_path in [tmp_path / fname, artifact_dir / fname]:
            fig.savefig(fig_path, dpi = 150)
        plt.close(fig)

    ### Write status and check tolerance
    max_dev = max(np.nanmax(dev) for dev in deviations.values())
    max_drift = max(np.nanmax(drift) for drift in drifts.values())
    passed = np.isfinite(max_dev) and max_dev <= rtol
    lines = [
        "PASS" if passed else "FAIL",
        f"rtol = {rtol:.4f} max_rel_dev = {max_dev:.6f} "
        f"max_ref_drift = {max_drift:.6f}",
        f"ntones = {ntones_list} amplitude = {amplitude} nsamps = {nsamps}",
        f"sequence = {sequence}",
        f"duration_s = {time.perf_counter() - t0:.1f}",
    ]
    for module_idx, dev in deviations.items():
        fprobe = data[module_idx][0]
        for fi, devi, drifti in zip(fprobe, dev, drifts[module_idx]):
            devs = ' '.join(f'{d:.6f}' for d in devi)
            drifts_str = ' '.join(f'{d:.6f}' for d in drifti)
            lines.append(f"Module {module_idx}, {fi / 1e9:.4f} GHz: "
                         f"rel_dev = {devs} ref_drift = {drifts_str}")
    status_text = "\n".join(lines) + "\n"
    fname = 's21_vs_ntones_status.txt'
    for status_path in [tmp_path / fname, artifact_dir / fname]:
        status_path.write_text(status_text)
    assert passed, status_text


################################################################################
# Helper functions
################################################################################
async def validate_ch_maps(crs):
    """
    Validates that channel frequencies and amplitudes on the 
    board correspond to the values stored in fres_map, ares_map 
    and nco_freqs.

    Parameters:
    crs (citkid.crs.instrument.CRS): CRS object. 
    """
    for module_idx, nco in crs.nco_freqs.items():
        if module_idx in crs.fres_map:
            fres = crs.fres_map[module_idx]
            ares = crs.ares_map[module_idx]
        else:
            assert module_idx not in crs.ares_map 
            fres = np.array([], dtype = np.float64)
            ares = np.array([], dtype = np.float64)
        N = len(fres) 
        async with crs.d.tuber_context() as ctx:
            for ch in range(1, 1025):
                ctx.get_frequency(
                    channel = ch,
                    module = module_idx
                )
                ctx.get_amplitude(
                    channel = ch,
                    module = module_idx
                )
            results = await ctx()
        fres_meas = np.array(results[::2], 
                             dtype = np.float64) 
        assert all(fres_meas[N:] == 0.0)
        fres_meas += nco
        ares_meas = np.array(results[1::2], 
                             dtype = np.float64)
        assert all(ares_meas[N:] == 0.0)
        
        assert np.allclose(
            fres, 
            fres_meas[:N], 
            atol = 1e-3
        )
        
        full_scale_dbm = crs.module_cfg[module_idx]['full_scale_dbm']
        ares_amp = 10 ** ((ares - full_scale_dbm) / 20)
        assert np.allclose(
            ares_amp, 
            ares_meas[:N], 
            atol = 1e-7
        )

class TqdmSpy:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        stub = _TqdmStub(args[0] if args else None, kwargs)
        self.calls.append((args, kwargs, stub))
        return stub


class _TqdmStub:
    def __init__(self, iterable, kwargs = None):
        self.iterable = iterable
        self.desc = None if kwargs is None else kwargs.get("desc")
        self.n = 0

    def __iter__(self):
        return iter(self.iterable if self.iterable is not None else [])

    def set_description(self, desc):
        self.desc = desc

    def refresh(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False
