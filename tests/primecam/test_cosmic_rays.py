"""
Tests for the legacy high-energy event (HEE) removal in
citkid.primecam.noise.cosmic_rays (GitHub issue 22: "Mean of empty slice"
warnings from the before/after average).
"""
import warnings

import numpy as np
import pytest

with warnings.catch_warnings():
    warnings.simplefilter('ignore', DeprecationWarning)
    from citkid.primecam.noise import cosmic_rays as cr

TS = 10e-6


def _stream(n = 20000, peaks = (5000,), seed = 0):
    """theta with downward events of 1 rad at the given indices."""
    rng = np.random.default_rng(seed)
    theta = 0.01 * rng.normal(size = n)
    for p in peaks:
        # sharp events: the legacy detector finds several peaks in a long
        # decaying tail
        seg = theta[p:p + 3]
        seg -= np.array([1., 0.5, 0.2])[:len(seg)]
    A = 1 + 0.01 * rng.normal(size = n)
    return theta, A


def _run(theta, A, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        return cr.remove_cosmic_rays(theta, A, TS, **kw)


def test_event_is_removed():
    theta, A = _stream()
    idx, th, a = _run(theta, A)
    assert len(idx) == 1 and abs(idx[0] - 5000) < 5
    assert np.min(th) > -0.2
    assert np.all(np.isfinite(th)) and np.all(np.isfinite(a))


def test_nan_on_both_sides_gives_no_warning():
    """Samples with no finite data before or after the cut become NaN,
    with no warning; the rest are the mean of what is finite."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        f = cr._fill([1., np.nan, np.nan], [3., 5., np.nan], 3)
        np.testing.assert_allclose(f[:2], [2., 5.])
        assert np.isnan(f[2])
        assert np.isnan(cr._fill([np.nan], [np.nan], 1)[0])
        # sides shorter than the cut: the mean of everything finite
        assert cr._fill([1.], [3.], 4)[0] == 2.


@pytest.mark.parametrize('kw', [dict(cr_removal_time = 1e-6),
                                dict(cr_removal_time = 1e-3)])
def test_empty_or_edge_cuts_give_no_warning(kw):
    """A cut shorter than a sample, and an event at the very end of the
    data, are handled without warnings; the last sample is cut too."""
    theta, A = _stream(peaks = (5000, 19985))
    idx, th, a = _run(theta, A, **kw)
    assert len(idx) == 2
    if kw['cr_removal_time'] > TS:
        assert th[-1] > -0.2

