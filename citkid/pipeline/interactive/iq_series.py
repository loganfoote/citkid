"""
Interactive IQ fitting across a series of measurements, e.g. a power or
temperature series.

For each resonator (data_idx), displays:
  - Left:  scatter plot of a user-defined y value vs the series parameter, and
           a ``|S21|`` waterfall for all series indices.
  - Right: GainFitPanel + IQFitPanel driven by the selected series index.

One ``citkid.pipeline.analysis.AnalysisRunner`` is created per series
index.  Each runner manages its own DataSet, storing results in a dedicated
zarr subgroup (``series_000/``, ``series_001/``, …).

Unlike pipeline.interactive (which uses runs), pipeline has a single active
state per series index. Re-running a step automatically invalidates downstream
outputs.

Examples:
    import zarr
    from citkid.pipeline.interactive.iq_series import run_iq_series

    def make_custom_steps(series_idx):
        # Return list[plStep] that load data for this series index.
        ...

    run_iq_series(
        make_custom_steps=make_custom_steps,
        cal_yaml_path='iq',
        analysis_yaml_path='iq',
        root=zarr.open_group('analysis.zarr', 'a'),
        n_series=7,
        x_param_name='ares',
        x_name='Power (dBm)',
        y_param_name='a',
        data_idxs=[0, 3, 7],  # optional subset of resonators; None = all
    )

Keyboard shortcuts:
A / ←       previous resonator
D / →       next resonator
W / ↑       previous series index
S / ↓       next series index
R           auto-scale all plots
B           mark the tone bad
X           mark the selected series point bad
⇧X          mark all series points bad
Ctrl+⇧X     mark the selected series point and all points with larger x bad
1, 2, …     run panel N and all following panels (same as its Run)
H           show / hide the help dialog

Mouse (series plot):
Click a point   select that series point
Shift+click     with ``y_target``: choose the x under the cursor for this
                resonator, instead of the x its fit gives
Drag the line   same (the vertical line marks the chosen x)
"""

import concurrent.futures
import threading
import numpy as np
import zarr
import pyqtgraph as pg
from ...qt_compat import fg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from ..analysis import AnalysisRunner
from ..dataset import DataSet, _io_lock_for, _retry_io, reopen_group
from . import marks as _marks
from ...res.mask import nearby_tone_mask
from ...res.util import qi_qc
from ..framework import LazyAttr
# SeriesXYFit is re-exported.
from ..series_xy_fit import SeriesXYFit, SeriesXYFitStore  # noqa: F401
from ...qt_compat import (
    PlainAxisItem,
    TITLE_BAR_MARGIN,
    Qt as _Qt,
    available_screen_geometry,
    delete_on_close,
    fit_window_to_screen,
    get_qapp,
    responsive_busy,
    run_responsive,
    scroll_area_content_height,
    scroll_area_min_width,
    vbox_height_for_width,
)
from . import gain      # noqa: F401 — registers GainFitPanel
from . import fit_iq    # noqa: F401 — registers IQFitPanel
from .core import (
    PANEL_HELP,
    PLOT_HELP,
    StatusLabel,
    _SectionHeader,
    compact_combo,
    get_panel_class,
    hint_label,
    scale_plot_fonts,
    shrink_to_fit,
    toggle_help_dialog,
    widget_font_stylesheet,
)


# Attribute on the state group holding viewed / pre-fitted rows.
_STATE_ATTR = 'series_state'


def resume_position(data_idxs, viewed, last_data_idx):
    """
    Pick where a resumed session starts in ``data_idxs``.

    The session starts at the first entry of ``data_idxs`` the user hasn't
    viewed (moved on from), or at ``last_data_idx`` (open when the last
    session closed) if that comes first. When the user stepped through to a
    row and closed there, that row is where the session resumes. Earlier
    rows that were never viewed (e.g. new entries in ``data_idxs``) come
    first, so stepping forward from the start never skips an entry.

    Parameters:
    data_idxs (list of int): Data indices to review, in order.
    viewed (set of int): Data indices the user has viewed and moved on from.
    last_data_idx (int or None): Data index open when the last session
        closed, or None if unknown (no saved state, or state saved by an
        older version).

    Returns:
    start_pos (int): Position in ``data_idxs`` to start at; 0 if every
        entry was viewed and ``last_data_idx`` isn't one of them.
    """
    candidates = [pos for pos, di in enumerate(data_idxs)
                  if int(di) not in viewed or int(di) == last_data_idx]
    return candidates[0] if candidates else 0


def nearby_tone_iq_mask(DS, data_idx):
    """
    Return a row's IQ fit mask that leaves out the sweep beyond the halfway
    points to the neighboring tones (``nearby_tone_mask``).

    Parameters:
    DS (DataSet): DataSet with ``ff``, ``fres`` and optionally ``res_idxs``
        (calibration tones, ``res_idxs < 0``, are not neighbors).
    data_idx (int): Row.

    Returns:
    mask (np.ndarray of bool): Mask over ``DS.ff[data_idx]``.
    """
    ff = np.asarray(DS.ff[data_idx], dtype=float)
    fres = np.asarray(DS.fres[:], dtype=float)
    try:
        neighbors = np.asarray(DS.res_idxs[:]) >= 0
    except Exception:
        neighbors = np.ones(len(fres), dtype=bool)
    neighbors[int(data_idx)] = False
    return nearby_tone_mask(ff, fres[int(data_idx)], fres[neighbors])


# Panel grouping matching iq_analysis_template.yaml
_IQ_PANELS = [
    ('fit_gain',),
    ('fit_iq',),
]

# Viridis colour stops (t=0 → 1)
_VIRIDIS_STOPS = [
    (0.00, (68,   1,  84)),
    (0.25, (59,  82, 139)),
    (0.50, (33, 145, 140)),
    (0.75, (94, 201,  98)),
    (1.00, (253, 231,  37)),
]


def _confirm_overwrite_xy_fit(message):
    """
    Ask whether to overwrite saved xy fits from a different fit definition.

    Parameters:
    message (str): Description of the saved fits, shown in the popup.

    Returns:
    overwrite (bool): True if the user chose Overwrite, False if they chose
        Cancel or closed the popup.
    """
    box = QtWidgets.QMessageBox()
    box.setWindowTitle('Existing XY Fits Found')
    box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
    box.setText(message + '\n\nOverwrite them with the new fit, or cancel?')
    overwrite_btn = box.addButton(
        'Overwrite', QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
    cancel_btn = box.addButton(
        'Cancel', QtWidgets.QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel_btn)
    (getattr(box, 'exec', None) or box.exec_)()
    return box.clickedButton() is overwrite_btn


def _viridis_rgb(t):
    """Return an (R, G, B) tuple from a simple viridis approximation."""
    stops = _VIRIDIS_STOPS
    if t <= stops[0][0]:
        return stops[0][1]
    if t >= stops[-1][0]:
        return stops[-1][1]
    for j in range(len(stops) - 1):
        t0, c0 = stops[j]
        t1, c1 = stops[j + 1]
        if t0 <= t <= t1:
            alpha = (t - t0) / (t1 - t0)
            return tuple(int(c0[k] + alpha * (c1[k] - c0[k])) for k in range(3))
    return stops[-1][1]


def _series_color(i, n):
    """Return an (R, G, B) tuple for series index *i* of *n*."""
    return _viridis_rgb(i / max(n - 1, 1))


_AXIS_SCALES = ('linear', 'log')


def _nan_if_none(value):
    """
    Return NaN for None, else the value as a float.

    Parameters:
    value (float or None): Value.

    Returns:
    value (float): The value, or NaN.
    """
    return np.nan if value is None else float(value)


class SeriesValues:
    """
    One fixed value per series point, the same for every resonator.

    Use it when a quantity isn't stored in the DataSets but is known for each
    series point, e.g. the drive power or temperature of each measurement.
    It can be the plotted x or y (or a TS dropdown quantity).

    Attributes:
    values (np.ndarray): Value of each series point, in series order.
    """

    def __init__(self, values):
        """
        Store the values.

        Parameters:
        values (array-like): One number per series point.

        Raises:
        ValueError: If ``values`` is not a 1-D list of numbers.
        """
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or values.size == 0:
            raise ValueError(
                'series values must be a non-empty 1-D list of numbers')
        self.values = values

    def __len__(self):
        """
        Return the number of series points.
        """
        return len(self.values)

    def value(self, series_idx):
        """
        Return the value of one series point.

        Parameters:
        series_idx (int): Series index.

        Returns:
        value (float): The value (NaN if not finite).
        """
        value = float(self.values[int(series_idx)])
        return value if np.isfinite(value) else np.nan

    def __call__(self, AR, data_idx):
        """
        Not usable per runner: the value depends on the series index, which
        the series windows look up directly.

        Raises:
        TypeError: Always.
        """
        raise TypeError(
            'SeriesValues are looked up by series index, not by runner')


def _check_series_values(getter, n_series):
    """
    Check that a SeriesValues quantity has one value per series point.

    Parameters:
    getter (callable or SeriesValues): Quantity getter.
    n_series (int): Number of series points.

    Raises:
    ValueError: If ``getter`` is SeriesValues of the wrong length.
    """
    if isinstance(getter, SeriesValues) and len(getter) != n_series:
        raise ValueError(
            f'series values have {len(getter)} entries but there are '
            f'{n_series} series points')


def dataset_quantity(name):
    """
    Return a getter for a scalar DataSet parameter, for plotting.

    Parameters:
    name (str): Parameter name: per-row (one value per resonator) or global.

    Returns:
    getter (callable): ``getter(AR, data_idx)`` returning
        ``AR.DS.<name>[data_idx]`` (or the global value) as a float, or None
        if it is unavailable, not a single real number, or not finite.
    """
    def getter(AR, data_idx):
        """
        Read the parameter for one runner and resonator.
        """
        try:
            value = getattr(AR.DS, name)
            if isinstance(value, LazyAttr):
                value = value[data_idx]
            value = np.asarray(value)
            if value.size != 1 or np.iscomplexobj(value):
                return None
            value = float(value.reshape(()))
        except Exception:
            return None
        return value if np.isfinite(value) else None

    getter.__name__ = f'dataset_quantity_{name}'
    return getter


class _ChosenXLabel(pg.InfLineLabel):
    """
    Label of the chosen-x line, showing the data value rather than the plot
    coordinate (which is log10 of it on a log axis).

    Parameters:
    line (pg.InfiniteLine): The line.
    to_value (callable): ``to_value(coord) -> x``, plot coordinate to data
        value.
    **kwds: ``pg.InfLineLabel`` arguments (``text`` is a format with
        ``{value}``).
    """

    def __init__(self, line, to_value, **kwds):
        """
        Store the value converter and initialize the label.

        Parameters:
        line (pg.InfiniteLine): The line.
        to_value (callable): Plot coordinate to data value converter.
        **kwds: ``pg.InfLineLabel`` arguments.
        """
        self._to_value = to_value   # before the base class formats the label
        super().__init__(line, **kwds)

    def valueChanged(self):
        """
        Show the line's data value, and reposition the label.
        """
        if not self.isVisible():
            return
        self.setText(
            self.format.format(value=self._to_value(self.line.value())))
        self.updatePosition()


################################################################################
# Main window
################################################################################

class IQSeriesWindow(QtWidgets.QMainWindow):
    """
    Main window for interactive IQ fitting across a parameter series.

    Left panel: scatter of ``y_func(AR, data_idx)`` vs ``x_param_name`` for
    all series indices, plus a ``|S21|`` waterfall for the current resonator.

    Right panel: GainFitPanel + IQFitPanel for the currently selected series
    index and resonator.

    Parameters:
    ARs (list of AnalysisRunner): One per series index.
    x_param_name (str): Name of the pipeline parameter to use as the x value
        on the series scatter.  Loaded as ``AR.DS.<x_param_name>[data_idx]``
        for each (series_idx, data_idx) pair, so x can vary per resonator.
    x_name (str): Label for the x-axis of the series plot.
    y_func (callable): ``y_func(AR, data_idx) -> float | None``. Called for
        each (series_idx, data_idx) pair to get the scatter y value.  Return
        ``None`` if the result is not yet available.
    y_name (str): Label for the y-axis of the series plot.
    start_idx (int or None): Position in ``data_idxs`` to start at (not a
        ``data_idx``), clamped to the valid range, regardless of the saved
        state. None (default) resumes the last session (see
        ``state_group`` and ``resume_position``): at the data index that was
        open when it closed, or at an earlier entry of ``data_idxs`` that
        was never viewed; position 0 if there is no saved state.
    data_idxs (list of int or None): Data indices to review. They are
        sorted (duplicates dropped), and navigation steps through them in
        increasing order. Prefetching and background fitting only visit
        these rows. None (default) uses every row, ``0 .. nrows - 1``.
    title (str): Window title. Default 'IQ Series'.
    ui_scale (float): Font and widget size multiplier. Default 1.0.
    plot_scale (float): Plot area height multiplier. Default 1.0.
    parent (QWidget or None): Parent widget.
    state_group (zarr.Group or None): Group whose ``series_state`` attribute
        stores session state, so a later session can resume: the data
        indices the user has viewed and moved on from, the data index that
        is open (saved as it changes, so it is the one open at closing), and
        the rows already pre-fitted (including failed fits, which are not
        retried). Pre-fitting doesn't count as viewing. None (default) keeps
        state in memory only. Delete ``state_group.attrs['series_state']``
        to reset.
    xy_fit (SeriesXYFit or None): Optional fit of the series plot's y vs x
        data, one per resonator. Each resonator is fitted once its series points
        are pre-fitted, and again whenever its plotted x or y data changes.
        The fitted curve is drawn on the series plot and the parameters shown
        in its title. Fits are saved to ``xy_fit.group``, or to
        ``state_group/xy_fit`` if that is None (in memory if there is no
        state group either), as one ``popt`` array of shape (nrows, M) (see
        ``SeriesXYFitStore``). If the fit ``uses_guess``, the guess used for
        the open resonator is shown in inputs below the series plot; editing
        them refits with that guess (kept for that resonator), and Reset
        returns to the fit's own guess. None (default) disables fitting.
    panels (list of tuple or None): Step-name groups, one panel each, in
        order. None (default) uses the IQ panels ``[('fit_gain',),
        ('fit_iq',)]``.
    precompute_values (bool): If True, the background worker also computes
        the plotted x and y of every resonator (after pre-fitting it), so
        slow quantities, e.g. reduced PSDs, don't have to be computed when
        the user opens a resonator. Default False.
    background_fitting (bool): If True, a background worker pre-fits every
        resonator in ``data_idxs`` for every series point, using copies of
        the runners' datasets (``DataSet.copy``). Default False (rows are
        only fitted when opened).
    x_values (array-like, SeriesValues, or None): One fixed x value per series
        point (the same for every resonator), used instead of loading
        ``x_param_name`` from the DataSets, e.g. when each DataSet is one
        drive power that isn't stored in it. None (default) loads x from the
        DataSets. ``y_func`` may also be a ``SeriesValues``.
    xscale, yscale (str): Series-plot axis scales. Can be 'linear' (default)
        or 'log' (base 10; points with x or y <= 0 are not drawn). Log scale
        can also be toggled from the plot's right-click menu.
    hold_series_point (bool): Initial state of the Hold Series Point
        toggle. If on, the selected series point stays selected when the
        data index changes (its panels show the new row). If off (default),
        changing the data index deselects it.
    mask_nearby_tones (bool): If True, a row's default IQ fit mask (when
        it has no saved mask, including in background pre-fits) cuts the
        sweep halfway to the nearest other tone on each side
        (``citkid.res.mask.nearby_tone_mask``, keeping at least 25% of the
        sweep). Other tones are the DataSet's ``fres``, without calibration
        tones (``res_idxs < 0``). Reset Mask returns to this default. If
        False (default), the default mask is the whole sweep.
    y_target (float or None): Target y value, to choose an x for each
        resonator. Needs ``xy_fit``. The x at which the resonator's fit
        reaches the target (``xy_fit.x_at_y``) is marked by a dashed
        vertical line on the series plot, with the value and its source
        shown below the plot. Shift+click on the plot, or drag the line, to
        choose a different x for that resonator (solid line); Reset returns
        to the fit's value. The target can be edited below the plot, which
        recomputes the fit's x for every resonator (not the ones you
        chose). The chosen x values are saved with the fits as ``x_chosen``
        (nrows,) and ``x_chosen_user`` (see ``SeriesXYFitStore``). None
        (default) chooses nothing.
    y_range (tuple or None): (lo, hi) the series plot's y axis is
        held to, with a 5% margin, whatever the data (e.g. the
        fit range of a_nl). Default None: fit the data.

    Notes:
    While the window is open, every dataset writes through its fast write
    buffer (``write_buffer``); the buffer is merged into the sharded arrays
    and each dataset's own ``write_buffer`` setting restored when the window
    closes.

    Raises:
    ValueError: If ``data_idxs`` is empty or contains indices outside
        ``0 .. nrows - 1``, series values don't have one entry per series
        point, ``xscale`` or ``yscale`` isn't 'linear' or 'log', or
        ``y_target`` is given without ``xy_fit``.
    RuntimeError: If the xy fit group holds fits from a different fit
        definition and the user cancels the overwrite popup.
    """

    _prefetch_status_changed = QtCore.pyqtSignal(str)
    _marks_saved = QtCore.pyqtSignal(str)
    # Offer Mark Bad Above (button and Ctrl+Shift+X).
    _MARK_BAD_ABOVE = True

    def __init__(
        self, ARs, x_param_name, x_name, y_func, y_name, start_idx=None,
        data_idxs=None, title="IQ Series", ui_scale=1.0, plot_scale=1.0,
        parent=None, state_group=None, xy_fit=None, panels=None,
        precompute_values=False, background_fitting=False, x_values=None,
        xscale='linear', yscale='linear', hold_series_point=False,
        mask_nearby_tones=False, y_target=None, y_range=None,
    ):
        """
        Build the window, toolbar, series plots and analysis panels.

        See the class docstring for parameter descriptions.
        """
        for name, scale in (('xscale', xscale), ('yscale', yscale)):
            if scale not in _AXIS_SCALES:
                raise ValueError(
                    f"{name} must be one of {_AXIS_SCALES}; got {scale!r}")
        if y_target is not None and xy_fit is None:
            raise ValueError('y_target needs an xy_fit to choose x from')
        super().__init__(parent)
        delete_on_close(self)  # destroy on the GUI thread when closed
        self._xscale, self._yscale = xscale, yscale
        self._hold_series_point = bool(hold_series_point)
        self._mask_nearby_tones = bool(mask_nearby_tones)
        self._ARs = list(ARs)
        self._x_param_name = x_param_name
        self._x_name = x_name
        self._y_func = y_func
        self._y_name = y_name
        # Quantity keys identify the plotted x and y in the value cache.
        self._x_key = x_param_name
        self._y_key = y_name
        self._x_getter = dataset_quantity(x_param_name)
        if x_values is not None:
            self._x_getter = (
                x_values if isinstance(x_values, SeriesValues)
                else SeriesValues(x_values))
            self._x_key = f'series values: {x_name}'
        _check_series_values(self._x_getter, len(self._ARs))
        _check_series_values(self._y_func, len(self._ARs))
        self._panel_spec = (
            list(panels) if panels is not None else list(_IQ_PANELS))
        self._precompute_values = bool(precompute_values)
        self._background_fitting = bool(background_fitting)
        # Buffer writes during the session; restored in closeEvent.
        self._original_write_buffer = []
        for AR in self._ARs:
            self._original_write_buffer.append(
                getattr(AR.DS, 'write_buffer', False))
            AR.DS.write_buffer = True
        self._ui_scale = ui_scale
        self._plot_scale = plot_scale
        self._n_series = len(self._ARs)

        # Nothing selected until the user clicks.
        self._series_idx: int | None = None

        try:
            self._nrows = int(self._ARs[0].DS.nrows)
        except Exception:
            self._nrows = 1

        # Rows to review, in increasing order; navigation moves by position
        # in this list.
        if data_idxs is None:
            self._data_idxs = list(range(self._nrows))
        else:
            self._data_idxs = sorted(
                {int(di) for di in np.atleast_1d(data_idxs)})
        if not self._data_idxs:
            raise ValueError('data_idxs must contain at least one data index')
        bad = [di for di in self._data_idxs if not 0 <= di < self._nrows]
        if bad:
            raise ValueError(
                f'data_idxs must be in 0 .. {self._nrows - 1}; got {bad}'
            )

        # Persistent session state (viewed and pre-fitted rows). Reopened,
        # since a group object keeps the attributes it first read (stale if
        # the store was deleted or changed since).
        if state_group is not None:
            state_group = reopen_group(state_group)
        self._state_group = state_group
        self._state_lock = threading.Lock()
        state = self._load_state()
        self._viewed_data_idxs: set[int] = set(
            state.get('viewed_data_idxs', []))
        last_data_idx = state.get('last_data_idx')
        # Rows already attempted for every series point (fitted, loaded, or
        # failed). They are not fitted again automatically; the user can
        # rerun panels.
        self._initialized_data_idxs: set[int] = set(
            state.get('prefit_attempted', []))

        # Optional y vs x fit, one per resonator
        self._xy_fit = xy_fit
        self._xy_store = None
        if xy_fit is not None:
            group = xy_fit.group
            if group is not None:
                group = reopen_group(group)
            else:
                group = (
                    state_group.require_group('xy_fit')
                    if state_group is not None
                    else zarr.open_group(zarr.storage.MemoryStore(), mode='w'))
            store = SeriesXYFitStore(group, xy_fit, self._nrows, self._n_series)
            if not store.matches_definition():
                if not _confirm_overwrite_xy_fit(store.describe_existing()):
                    raise RuntimeError('User cancelled operation')
                store.clear()
            self._xy_store = store

        # Optional target y: an x is chosen for every resonator from its fit
        # (or by the user) and marked on the series plot. The fit's values
        # are recomputed here in case the target changed since they were saved.
        self._y_target = None if y_target is None else float(y_target)
        self._y_range = None if y_range is None else \
            (float(y_range[0]), float(y_range[1]))
        if self._y_target is not None:
            self._xy_store.y_target = self._y_target
            self._recompute_fit_chosen_x()

        if start_idx is None:
            start_idx = resume_position(
                self._data_idxs, self._viewed_data_idxs, last_data_idx)
        self._nav_pos = max(0, min(int(start_idx), len(self._data_idxs) - 1))
        self._data_idx = self._data_idxs[self._nav_pos]

        # x and y of the current quantities: {data_idx: array (n_series,)}
        self._x_cache: dict = {}
        self._y_cache: dict = {}
        # Every computed value: {(quantity_key, series_idx, data_idx): float}.
        # Kept across quantity changes, and filled by the background worker
        # when precompute_values is set.
        self._values: dict = {}
        self._restart_background = False

        # Prefetch state
        self._prefetch_thread: threading.Thread | None = None
        self._prefetching_idx: int | None = None
        self._prefetched_idx: int | None = None
        self._init_all_thread: threading.Thread | None = None
        self._init_all_stop = threading.Event()
        self._init_all_current_di: int | None = None
        self._worker_ars = None  # built once by the background thread

        # Bad marks (Shift+X) are saved by one background writer, in order.
        # _pending_marks maps data_idx -> futures not yet known to be done.
        self._mark_writer = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='series-mark-bad')
        self._pending_marks: dict = {}
        self._prefetch_status_changed.connect(self._on_prefetch_status)
        self._marks_saved.connect(self._on_marks_saved)
        QtWidgets.QApplication.instance().installEventFilter(self)

        self.setWindowTitle(title)

        # ---- central layout ----
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)

        outer.addWidget(self._build_toolbar(), 0)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        outer.addWidget(splitter, 1)
        self._splitter = splitter

        splitter.addWidget(self._build_series_plots())

        # Right: panel stack inside a scroll area
        self._right_scroll = QtWidgets.QScrollArea()
        self._right_scroll.setWidgetResizable(True)
        self._panel_container = QtWidgets.QWidget()
        self._panel_layout = QtWidgets.QVBoxLayout(self._panel_container)
        self._panel_layout.setAlignment(_Qt.AlignTop)
        self._panel_layout.setSpacing(6)
        self._right_scroll.setWidget(self._panel_container)
        splitter.addWidget(self._right_scroll)

        splitter.setSizes([480, 720])

        # Apply font scaling
        central.setStyleSheet(widget_font_stylesheet(ui_scale))

        # Build the analysis panels — use ARs[0] as placeholder until the
        # user selects a series point by clicking the scatter.
        self.panels = []
        AR = self._ARs[0]
        for i, step_names_tuple in enumerate(self._panel_spec):
            cls = get_panel_class(step_names_tuple)
            panel = cls(
                AR, step_names_tuple,
                data_idx=self._data_idx,
                ui_scale=ui_scale,
                plot_scale=plot_scale,
                parent=self,
            )
            panel.panel_index = i
            if self._mask_nearby_tones and hasattr(panel, 'default_iq_mask'):
                panel.default_iq_mask = self._default_iq_mask
            panel.downstream_rerun.connect(self._on_panel_rerun)
            panel.marked_bad.connect(self._on_panel_marked_bad)
            panel.run_from_here.connect(
                lambda p=panel: self._run_through_panel(p.panel_index)
            )
            self._add_panel(panel)
        self._update_panels_enabled()

        # ---- keyboard shortcuts ----
        for seq in ('D', 'Right'):
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.activated.connect(lambda: self._advance_resonator(+1))
        for seq in ('A', 'Left'):
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.activated.connect(lambda: self._advance_resonator(-1))
        for seq in ('S', 'Down'):
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.activated.connect(lambda: self._advance_series(+1))
        for seq in ('W', 'Up'):
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.activated.connect(lambda: self._advance_series(-1))
        sc_r = QtGui.QShortcut(QtGui.QKeySequence('R'), self)
        sc_r.activated.connect(self._autoscale_all)
        # X: the fit point (every panel's outputs) bad; B: the tone
        sc_x = QtGui.QShortcut(QtGui.QKeySequence('X'), self)
        sc_x.activated.connect(self._mark_all_bad)
        QtGui.QShortcut(QtGui.QKeySequence('B'), self,
                        activated = self._toggle_tone_bad)
        QtGui.QShortcut(QtGui.QKeySequence('N'), self,
                        activated = self._add_note)
        QtGui.QShortcut(QtGui.QKeySequence('H'), self,
                        activated=self._toggle_help)
        # N: run panel N and all following
        for idx in range(1, 10):
            _sc = QtGui.QShortcut(QtGui.QKeySequence(str(idx)), self)
            _sc.activated.connect(
                lambda _i=idx - 1: self._run_through_panel(_i))

        self._fit_to_screen(round(1400 * ui_scale))
        QtCore.QTimer.singleShot(0, self._auto_initialize_all)

    def _fit_to_screen(self, width: int):
        """
        Size the window to show every panel without scrolling, and center it.

        The width is set first, since the word-wrapped toolbar hints make the
        needed height depend on it. The splitter then gives the panels 60% of
        the width, or at least the width they need to avoid a horizontal
        scrollbar, with the plots taking the rest. If the panels are taller
        than the screen, their plots shrink, then the fonts
        (``core.shrink_to_fit``); only past those limits do they scroll.

        Parameters:
        width (int): Preferred width in logical pixels (shrunk to fit the
            screen).
        """
        # Apply styles and fonts, and the layout's minimum size, before
        # measuring; otherwise a hidden window measures text at the wrong
        # font and width.
        self.ensurePolished()
        self.layout().activate()
        fit_window_to_screen(self, frac=0.9, size=(width, 1),
                             height_margin=TITLE_BAR_MARGIN)
        self._splitter.setSizes(self._splitter_sizes())
        geom = available_screen_geometry()
        plots = [w for panel in self.panels
                 for w in panel.findChildren(pg.GraphicsLayoutWidget)]
        shrink_to_fit(self, self._content_height, plots, self._ui_scale,
                      geom.height() - TITLE_BAR_MARGIN, geom.width())
        self._splitter.setSizes(self._splitter_sizes())
        fit_window_to_screen(self, frac=0.9,
                             size=(self.width(), self._content_height()),
                             height_margin=TITLE_BAR_MARGIN)

    def _splitter_sizes(self) -> list:
        """
        Return [plots, panels] splitter widths for the window's current width.

        Returns:
        sizes (list of int): Widths in logical pixels. The panels get 60% of
            the space, or at least the width they need to avoid a horizontal
            scrollbar, but never so much that the plots drop below their
            minimum width.
        """
        margins = self.centralWidget().layout().contentsMargins()
        total = (self.width() - margins.left() - margins.right()
                 - self._splitter.handleWidth())
        # The splitter honours an explicit minimum width as well as the hint.
        plots = self._plots_widget
        plots_min = max(plots.minimumSizeHint().width(), plots.minimumWidth())
        panels = max(round(0.6 * total),
                     scroll_area_min_width(self._right_scroll))
        panels = min(panels, total - plots_min)
        return [total - panels, panels]

    def _content_height(self) -> int:
        """
        Return the window height that shows every panel without scrolling,
        at the window's current width.

        The series plots on the left stretch to any height, so only their
        minimum height counts.

        Returns:
        height (int): Height of the toolbar (wrapped at the current width)
            plus the taller of the full panel stack and the plots' minimum
            height, in logical pixels.
        """
        splitter_height = max(
            scroll_area_content_height(self._right_scroll,
                                       width=self._splitter_sizes()[1]),
            max(self._plots_widget.minimumSizeHint().height(),
                self._plots_widget.minimumHeight()),
        )
        return vbox_height_for_width(
            self.centralWidget().layout(), self.width(),
            {self._splitter: splitter_height},
        )

    # ------------------------------------------------------------------
    # Build helpers
    # ------------------------------------------------------------------

    def _build_toolbar(self) -> QtWidgets.QWidget:
        """
        Build the three-row toolbar.

        Row 1 holds navigation, series selection and status labels, row 2
        the batch-action buttons, and row 3 the shortcut hints, on a row of
        their own so they always have the full width to wrap in.

        Returns:
        w (QWidget): The toolbar widget.
        """
        w = QtWidgets.QWidget()
        rows = QtWidgets.QVBoxLayout(w)
        rows.setContentsMargins(4, 2, 4, 2)
        rows.setSpacing(2)
        layout = QtWidgets.QHBoxLayout()
        layout.setSpacing(8)
        row2 = QtWidgets.QHBoxLayout()
        row2.setSpacing(8)
        rows.addLayout(layout)
        rows.addLayout(row2)

        # Resonator navigation
        self._res_prev_btn = QtWidgets.QPushButton('◀')
        self._res_prev_btn.setFixedWidth(30)
        self._res_prev_btn.setToolTip('Previous resonator  (A / ←)')
        self._res_prev_btn.clicked.connect(lambda: self._advance_resonator(-1))
        layout.addWidget(self._res_prev_btn)

        self._res_label = QtWidgets.QLabel()
        self._res_label.setMinimumWidth(60)
        self._res_label.setAlignment(_Qt.AlignCenter)
        layout.addWidget(self._res_label)

        self._res_next_btn = QtWidgets.QPushButton('▶')
        self._res_next_btn.setFixedWidth(30)
        self._res_next_btn.setToolTip('Next resonator  (D / →)')
        self._res_next_btn.clicked.connect(lambda: self._advance_resonator(+1))
        layout.addWidget(self._res_next_btn)

        layout.addWidget(QtWidgets.QLabel('data_idx:'))
        self._data_idx_spin = QtWidgets.QSpinBox()
        # A typed row applies on Enter or when the box loses focus
        self._data_idx_spin.setKeyboardTracking(False)
        self._data_idx_spin.setMinimum(min(self._data_idxs))
        self._data_idx_spin.setMaximum(max(self._data_idxs))
        self._data_idx_spin.setValue(self._data_idx)
        self._data_idx_spin.valueChanged.connect(self._on_data_idx_spin_changed)
        layout.addWidget(self._data_idx_spin)

        layout.addSpacing(16)

        # Series selection — dropdown showing index + x value for each series
        # point
        self._series_combo_label = QtWidgets.QLabel(
            f'series index, {self._x_name}:')
        layout.addWidget(self._series_combo_label)
        self._series_combo = compact_combo(QtWidgets.QComboBox(), 16)
        for i in range(self._n_series):
            self._series_combo.addItem(f'{i + 1}, —')
        self._series_combo.setCurrentIndex(-1)  # nothing selected on startup
        self._series_combo.currentIndexChanged.connect(
            self._on_series_combo_changed)
        layout.addWidget(self._series_combo)

        self._add_toolbar_controls(layout)

        layout.addStretch()

        # Row 2: batch actions. Row 3: word-wrapping shortcut hints.
        bad_above = ('   [Ctrl+⇧X] mark bad above' if self._MARK_BAD_ABOVE
                     else '')
        choose = '   [⇧click] choose x' if self._y_target is not None else ''
        self._hints_label = hint_label(
            '[A/D] resonator   [W/S] series point   [R] rescale   '
            '[B] tone bad   [N] note   [X] point bad'
            f'   [⇧X] all points bad{bad_above}   [1-9] run+following'
            f'   [⇧1-9] run panel only   [⇧A] apply to all{choose}'
            '   [H] help'
        )

        apply_all_btn = QtWidgets.QPushButton('Apply to All')
        apply_all_btn.setToolTip(
            'Apply current panel settings to every dataset in the active '
            'series and save'
        )
        apply_all_btn.clicked.connect(self._apply_to_all)
        row2.addWidget(apply_all_btn)

        mark_all_series_bad_btn = QtWidgets.QPushButton('Mark All Series Bad')
        mark_all_series_bad_btn.setToolTip(
            'Mark all series indices for the current resonator as bad '
            '(Shift+X); asks whether to keep the tone or remove it from '
            'the tuned set'
        )
        mark_all_series_bad_btn.clicked.connect(self._mark_all_series_bad)
        row2.addWidget(mark_all_series_bad_btn)

        tone_bad_btn = QtWidgets.QPushButton('Mark Tone Bad')
        tone_bad_btn.setToolTip(
            "Record this resonator as bad in the store's tone marks, with "
            'a reason: it is removed from the tuned set (B; B again '
            'clears the mark)'
        )
        tone_bad_btn.clicked.connect(self._mark_tone_bad)
        QtGui.QShortcut(QtGui.QKeySequence('M'), self,
                        activated = self._mark_tone_bad)
        QtGui.QShortcut(QtGui.QKeySequence('Ctrl+M'), self,
                        activated=self._mark_tone_bad)
        row2.addWidget(tone_bad_btn)

        note_btn = QtWidgets.QPushButton('Add Note')
        note_btn.setToolTip(
            "Record a note on this resonator in the store's tone marks; "
            'the tone is kept (N)'
        )
        note_btn.clicked.connect(self._add_note)
        QtGui.QShortcut(QtGui.QKeySequence('T'), self,
                        activated = self._add_note)
        QtGui.QShortcut(QtGui.QKeySequence('Ctrl+T'), self,
                        activated=self._add_note)
        row2.addWidget(note_btn)

        if self._MARK_BAD_ABOVE:
            mark_bad_above_btn = QtWidgets.QPushButton('Mark Bad Above')
            mark_bad_above_btn.setToolTip(
                'Mark the selected series point and every point with a '
                f'larger x ({self._x_name}) as bad for the current resonator '
                '(Ctrl+Shift+X)'
            )
            mark_bad_above_btn.clicked.connect(self._mark_bad_above)
            row2.addWidget(mark_bad_above_btn)

        self._hold_series_btn = QtWidgets.QPushButton('Hold Series Point')
        self._hold_series_btn.setCheckable(True)
        self._hold_series_btn.setChecked(self._hold_series_point)
        self._hold_series_btn.setToolTip(
            'On: hold the selected series point when the data index '
            'changes. Off: deselect it.'
        )
        self._hold_series_btn.toggled.connect(self._on_hold_series_toggled)
        row2.addWidget(self._hold_series_btn)

        # Status messages must not widen the toolbar (and so the window)
        # when their text changes. The apply status takes the spare width.
        self._apply_status_label = StatusLabel(min_width=120)
        layout.addWidget(self._apply_status_label, 1)
        # The tone's marks (BAD with its reason, notes), kept current
        self._marks_label = StatusLabel(min_width=120)
        self._marks_label.setToolTip("The tone's marks in the store: bad "
                                     'with its reason, and notes')
        layout.addWidget(self._marks_label, 1)

        self._prefetch_label = StatusLabel(min_width=110)
        self._prefetch_label.setToolTip(
            'Background prefetch status for the next resonator')
        layout.addWidget(self._prefetch_label)

        row2.addStretch(1)
        rows.addWidget(self._hints_label)
        self._update_res_label()
        return w

    def _help_sections(self):
        """
        Return the help dialog's contents (see ``toggle_help_dialog``).

        Returns:
        sections (list): ``(heading, [(keys, description), ...])`` pairs.
        """
        keys = [
            ('A / D  or  Left / Right', 'Previous / next data index'),
            ('W / S  or  Up / Down', 'Previous / next series point'),
            ('R', 'Rescale every plot'),
            ('B', "Mark the tone bad with a reason, in the store's tone "
                  'marks (B again clears the mark); M too'),
            ('N', "Add a note on the tone to the store's tone marks; T "
                  'too'),
            ('X', 'Mark the selected series point bad (every panel)'),
            ('Shift+X', 'Mark every series point bad for this data index'),
        ]
        if self._MARK_BAD_ABOVE:
            keys.append(('Ctrl+Shift+X', 'Mark the selected series point and '
                         'every point with a larger x bad'))
        keys += [
            ('Shift+A', 'Apply the panel settings to every series point '
                        'at this data index, and save'),
            ('1-9', 'Run panel N and every panel after it (Run+)'),
            ('Shift+1-9', 'Run panel N only'),
            ('H', 'Show / hide this help'),
        ]
        toolbar = [
            ('◀ / ▶, data_idx', 'Previous / next data index, or type one'),
            ('Series index', 'Select a series point'),
            ('Apply to All', 'Same as Shift+A'),
            ('Mark All Series Bad', 'Same as Shift+X'),
        ]
        if self._MARK_BAD_ABOVE:
            toolbar.append(('Mark Bad Above', 'Same as Ctrl+Shift+X'))
        toolbar += self._extra_toolbar_help()
        toolbar.append(('Hold Series Point', 'On: keep the selected series '
                        'point selected when the data index changes. Off: '
                        'deselect it'))
        series = [
            ('Click a point', 'Select that series point; the panels on the '
                              'right show it'),
            ('Waterfall', '|S21| of every series point at this data index'),
        ]
        if self._xy_fit is not None:
            series.append(('Fit curve', f'{self._xy_fit.name} fit of the '
                           'plotted points, refit whenever they change'))
            if self._xy_fit.uses_guess:
                series.append(('Guess inputs', 'Edit a guess and press '
                               'Enter to refit with it; Reset refits with '
                               "the fit's own guess"))
        if self._y_target is not None:
            series += [
                ('Vertical line', f'x chosen for the target {self._y_name}: '
                                  'dashed from the fit, solid chosen by you'),
                ('Shift+click', 'Choose the x under the cursor for this data '
                                "index, instead of the fit's"),
                ('Drag the line', 'Same as Shift+click'),
                (f'target {self._y_name}', 'Edit and press Enter to recompute '
                                           "the fit's x for every data index"),
                ('Reset', 'Drop your choice for this data index; use the '
                          "fit's x"),
            ]
        return [('Keyboard', keys), ('Toolbar', toolbar),
                ('Series plot', series), PANEL_HELP, PLOT_HELP]

    def _extra_toolbar_help(self):
        """
        Return help items for the controls ``_add_toolbar_controls`` adds.

        Returns:
        items (list): ``(name, description)`` pairs; none here.
        """
        return []

    def _toggle_help(self):
        """Show or hide the help dialog (H key)."""
        toggle_help_dialog(self, self.windowTitle(), self._help_sections())

    def _add_toolbar_controls(self, layout):
        """
        Add extra controls to the first toolbar row. Override in subclasses.

        Parameters:
        layout (QHBoxLayout): First toolbar row, after the series selector.
        """

    def _build_series_plots(self) -> QtWidgets.QWidget:
        """
        Build the left-side series-plot widget.

        Returns:
        widget (QWidget): The series and waterfall plots, with any inputs
            below them.
        """
        gw = pg.GraphicsLayoutWidget()
        gw.setMinimumWidth(380)

        # Top: y vs x scatter. Plain tick numbers: no SI prefix scaling of
        # the label ("(x0.001)"), scientific notation only beyond 1e4 and
        # 1e-4.
        self._plot_series = gw.addPlot(
            row=0, col=0, title='Series',
            axisItems={'left': PlainAxisItem('left'),
                       'bottom': PlainAxisItem('bottom')})
        self._plot_series.setLabel('left', self._y_name)
        self._plot_series.setLabel('bottom', self._x_name)
        self._plot_series.showGrid(x=True, y=True, alpha=0.3)
        # Axes and the fit curve follow the log mode; the scatter points are
        # placed in log coordinates by _plot_coords. Also redraw when log
        # mode is toggled from the right-click menu.
        self._plot_series.setLogMode(x=self._xscale == 'log',
                                     y=self._yscale == 'log')
        for check in (self._plot_series.ctrl.logXCheck,
                      self._plot_series.ctrl.logYCheck):
            check.toggled.connect(self._on_series_log_mode_changed)

        # One ScatterPlotItem per series index so each gets its own colour.
        # The spot's `data` field carries the series index for click handling.
        self._scatter_items = []
        for i in range(self._n_series):
            r, g, b = _series_color(i, self._n_series)
            si = pg.ScatterPlotItem(
                size=10,
                pen=pg.mkPen(None),
                brush=pg.mkBrush(r, g, b, 200),
            )
            si.sigClicked.connect(self._on_scatter_clicked)
            self._plot_series.addItem(si)
            self._scatter_items.append(si)

        # Ring marker for the currently selected series index
        self._selected_marker = pg.ScatterPlotItem(
            size=16,
            pen=pg.mkPen(fg(), width=2),
            brush=pg.mkBrush(0, 0, 0, 0),
        )
        self._plot_series.addItem(self._selected_marker)

        # Optional fitted y(x) curve. ignoreBounds keeps it out of
        # auto-ranging, so the axes follow the data even if the fit
        # extrapolates far outside it.
        self._xy_fit_curve = None
        if self._xy_fit is not None:
            self._xy_fit_curve = pg.PlotDataItem(
                [], [], pen=pg.mkPen(fg(), width=1.5, style=_Qt.DashLine))
            self._plot_series.addItem(self._xy_fit_curve, ignoreBounds=True)

        # Optional chosen-x line (y_target): dashed where the fit chose the
        # x, solid where the user did. Dragging it, or Shift+clicking the
        # plot, chooses an x. Kept out of auto-ranging like the fit curve.
        self._chosen_x_line = None
        self._y_target_line = None
        if self._y_target is not None:
            color = (255, 170, 0)
            # The target itself, as a horizontal line
            self._y_target_line = pg.InfiniteLine(
                angle=0, pos=self._y_target,
                pen=pg.mkPen(color, width=1, style=_Qt.DashLine))
            self._plot_series.addItem(self._y_target_line,
                                      ignoreBounds=True)
            self._chosen_x_pens = {
                False: pg.mkPen(color, width=2, style=_Qt.DashLine),
                True: pg.mkPen(color, width=2),
            }
            self._chosen_x_line = pg.InfiniteLine(
                angle=90, movable=True, pen=self._chosen_x_pens[False],
                hoverPen=pg.mkPen(color, width=4))
            self._chosen_x_label = _ChosenXLabel(
                self._chosen_x_line, self._x_from_plot, text='{value:.4g}',
                position=0.92, color=color)
            self._chosen_x_line.setVisible(False)
            self._chosen_x_line.sigPositionChangeFinished.connect(
                self._on_chosen_x_dragged)
            self._plot_series.addItem(self._chosen_x_line, ignoreBounds=True)
            self._plot_series.scene().sigMouseClicked.connect(
                self._on_series_plot_clicked)

        # Bottom: |S21| waterfall
        self._plot_waterfall = gw.addPlot(row=1, col=0,
                                          title='|S21| Waterfall')
        self._plot_waterfall.setLabel('left', '|S21| + offset (dB)')
        self._plot_waterfall.setLabel('bottom', 'Frequency (Hz)')
        self._plot_waterfall.showGrid(x=True, y=True, alpha=0.3)
        self._waterfall_curves: list = []

        scale_plot_fonts(self._ui_scale, self._plot_series,
                         self._plot_waterfall)

        self._gw = gw
        self._plots_widget = gw
        self._guess_edits = []
        below = []
        if self._xy_fit is not None and self._xy_fit.uses_guess:
            below.append(self._build_guess_inputs())
        if self._y_target is not None:
            below.append(self._build_chosen_x_controls())
        if below:
            container = QtWidgets.QWidget()
            column = QtWidgets.QVBoxLayout(container)
            column.setContentsMargins(0, 0, 0, 0)
            column.addWidget(gw, 1)
            for widget in below:
                column.addWidget(widget)
            self._plots_widget = container
        return self._plots_widget

    def _build_chosen_x_controls(self) -> QtWidgets.QWidget:
        """
        Build the row below the series plot for the chosen x: the target y
        input, the chosen x and where it came from, and a Reset button.

        Returns:
        widget (QWidget): the row.
        """
        box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(box)
        row.setContentsMargins(4, 2, 4, 2)
        row.addWidget(QtWidgets.QLabel(f'target {self._y_name}:'))
        self._y_target_edit = QtWidgets.QLineEdit(f'{self._y_target:.6g}')
        self._y_target_edit.setMaximumWidth(80)
        self._y_target_edit.setToolTip(
            f'Target {self._y_name}; press Enter to recompute the x chosen '
            'from each fit (not the ones you chose)')
        self._y_target_edit.editingFinished.connect(self._on_y_target_edited)
        row.addWidget(self._y_target_edit)
        # Text changes mustn't resize the pane.
        self._chosen_status = StatusLabel()
        row.addWidget(self._chosen_status, 1)
        self._chosen_reset_btn = QtWidgets.QPushButton('Reset')
        self._chosen_reset_btn.setToolTip(
            "Drop your choice for this data index and use the fit's x again")
        self._chosen_reset_btn.clicked.connect(self._reset_chosen_x)
        row.addWidget(self._chosen_reset_btn)
        return box

    def _build_guess_inputs(self) -> QtWidgets.QWidget:
        """
        Build the inputs for the xy fit's guess, two parameters per row.

        Returns:
        widget (QWidget): the guess inputs, with a status label and a Reset
            button.
        """
        box = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(box)
        grid.setContentsMargins(4, 2, 4, 2)
        # Text changes mustn't resize the pane.
        self._guess_status = StatusLabel('xy fit guess')
        reset = QtWidgets.QPushButton('Reset')
        reset.setToolTip("Refit with the fit's own guess")
        reset.clicked.connect(self._reset_xy_guess)
        grid.addWidget(self._guess_status, 0, 0, 1, 3)
        grid.addWidget(reset, 0, 3)
        for i, name in enumerate(self._xy_fit.param_names):
            row, col = 1 + i // 2, 2 * (i % 2)
            edit = QtWidgets.QLineEdit()
            edit.setToolTip(f'Guess of {name}; press Enter to refit with it')
            edit.editingFinished.connect(self._on_xy_guess_edited)
            grid.addWidget(QtWidgets.QLabel(f'{name}:'), row, col)
            grid.addWidget(edit, row, col + 1)
            self._guess_edits.append(edit)
        return box

    def eventFilter(self, obj, event):
        """
        Intercept modified-letter key presses while this window is active.

        Parameters:
        obj (QObject): Object the event was sent to.
        event (QEvent): The event.

        Returns:
        handled (bool): True if the event was handled here (and filtered
            out).
        """
        if (event.type() == QtCore.QEvent.Type.KeyPress
                and self.isActiveWindow()):
            if self._handle_modified_letter_shortcut(event.key(),
                                                     event.modifiers()):
                return True
        return super().eventFilter(obj, event)

    def _handle_modified_letter_shortcut(self, key, modifiers) -> bool:
        """
        Handle shifted letter shortcuts that collide with plain-letter bindings.

        Ctrl+Shift+X marks the selected series point and all points above it
        bad (only in windows with ``_MARK_BAD_ABOVE``). Shift+A and Shift+X
        fire only without Ctrl.

        Parameters:
        key (int): Qt key code.
        modifiers (Qt.KeyboardModifiers): Modifiers held with the key.

        Returns:
        handled (bool): True if the key press was handled.
        """
        shift = bool(modifiers & _Qt.ShiftModifier)
        ctrl = bool(modifiers & _Qt.ControlModifier)
        if shift and ctrl and key == QtCore.Qt.Key.Key_X:
            if not self._MARK_BAD_ABOVE:
                return False
            self._mark_bad_above()
            return True
        if not shift or ctrl:
            return False
        if key == QtCore.Qt.Key.Key_A:
            self._apply_to_all()
            return True
        if key == QtCore.Qt.Key.Key_X:
            self._mark_all_series_bad()
            return True
        return False

    def _add_panel(self, panel):
        """
        Add a panel to the panel stack, under a collapsible section header.

        Parameters:
        panel (StepPanel): The panel. A separator is added before it unless
            it is the first panel.
        """
        if self.panels:
            sep = QtWidgets.QFrame()
            sep.setFrameShape(QtWidgets.QFrame.Shape.HLine)
            sep.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
            self._panel_layout.addWidget(sep)
        header = _SectionHeader(panel)
        self._panel_layout.addWidget(header)
        self.panels.append(panel)

    # ------------------------------------------------------------------
    # Persistent session state
    # ------------------------------------------------------------------

    def _load_state(self) -> dict:
        """
        Read saved session state from ``state_group``.

        Returns:
        state (dict): Keys ``viewed_data_idxs`` and ``prefit_attempted``
            (lists of int) and ``last_data_idx`` (int; missing in state saved
            by older versions). Empty if there is no state group or saved
            state.
        """
        if self._state_group is None:
            return {}
        try:
            with _io_lock_for(self._state_group):
                return dict(self._state_group.attrs.get(_STATE_ATTR, {}))
        except Exception as exc:
            print(f'Warning: could not read series window state: {exc}')
            return {}

    def _save_state(self):
        """
        Write the viewed and pre-fitted rows, and the open data index, to
        ``state_group``.

        Safe to call from the UI thread and the background worker.
        """
        if self._state_group is None:
            return
        with self._state_lock:
            state = {
                'viewed_data_idxs': sorted(self._viewed_data_idxs),
                'prefit_attempted': sorted(self._initialized_data_idxs),
                'last_data_idx': int(self._data_idx),
            }
            try:
                with _io_lock_for(self._state_group):
                    _retry_io(self._state_group.attrs.__setitem__,
                              _STATE_ATTR, state)
            except Exception as exc:
                print(f'Warning: could not save series window state: {exc}')

    def _mark_viewed(self, data_idx: int):
        """
        Record that the user has viewed a data index, and save the state
        (including the open data index).

        Parameters:
        data_idx (int): Data index the user is leaving.
        """
        with self._state_lock:
            self._viewed_data_idxs.add(int(data_idx))
        self._save_state()

    def _mark_attempted(self, data_idx: int):
        """
        Record that a row has been pre-fitted for every series point, and
        save it.

        Parameters:
        data_idx (int): Row that was fitted, loaded, or failed.
        """
        with self._state_lock:
            if int(data_idx) in self._initialized_data_idxs:
                return
            self._initialized_data_idxs.add(int(data_idx))
        self._save_state()

    # ------------------------------------------------------------------
    # Label helpers
    # ------------------------------------------------------------------

    def _update_res_label(self):
        """
        Show the position in ``data_idxs`` (1-based) and its length.
        """
        self._res_label.setText(
            f'{self._nav_pos + 1} / {len(self._data_idxs)}')

    def _update_series_combo_items(self, data_idx: int):
        """Repopulate every combo item text with the x value for *data_idx*."""
        self._series_combo.blockSignals(True)
        for i in range(self._n_series):
            xi = self._get_x_value(i, data_idx)
            label = f'{i + 1}, {xi:.4g}' if xi is not None else f'{i + 1}, —'
            self._series_combo.setItemText(i, label)
        self._series_combo.blockSignals(False)

    def _update_series_combo_selection(self):
        """
        Sync the combo's selected index to ``self._series_idx``, and enable
        the panels only while a series point is selected.
        """
        self._series_combo.blockSignals(True)
        self._series_combo.setCurrentIndex(
            -1 if self._series_idx is None else self._series_idx
        )
        self._series_combo.blockSignals(False)
        self._update_panels_enabled()

    def _update_panels_enabled(self):
        """
        Enable the panels only while a series point is selected. Before
        that, the panels hold a placeholder runner, and results run there
        would never be saved.
        """
        enabled = self._series_idx is not None
        for panel in getattr(self, 'panels', []):
            panel.setEnabled(enabled)

    def _require_series_point(self):
        """
        Check that a series point is selected, and say so in the status
        label if not.

        Returns:
        selected (bool): True if a series point is selected.
        """
        if self._series_idx is not None:
            return True
        self._apply_status_label.setText('Select a series point first')
        return False

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def _advance_resonator(self, delta: int):
        """
        Move ``delta`` positions through ``data_idxs``, clamped to its ends.

        Parameters:
        delta (int): Number of positions to move (negative moves back).
        """
        new_pos = max(0, min(len(self._data_idxs) - 1, self._nav_pos + delta))
        new_di = self._data_idxs[new_pos]
        if new_di != self._data_idx:
            self._set_data_idx(new_di)

    def _advance_series(self, delta: int):
        """
        Move ``delta`` series points, clamped to the ends. With nothing
        selected, moving forward starts at the first point and moving back
        at the last.

        Parameters:
        delta (int): Number of series points to move (negative moves back).
        """
        base = self._series_idx if self._series_idx is not None else (
            -1 if delta > 0 else self._n_series
        )
        new_si = max(0, min(self._n_series - 1, base + delta))
        if new_si != self._series_idx:
            self._set_series_idx(new_si)

    def _on_data_idx_spin_changed(self, value: int):
        """
        Jump to the data index typed or stepped to in the spin box.

        Values not in ``data_idxs`` snap to the nearest member in the
        direction of the change, so the arrows skip rows outside the subset.

        Parameters:
        value (int): New spin box value.
        """
        if value not in self._data_idxs:
            if value > self._data_idx:
                candidates = [di for di in self._data_idxs if di >= value]
                value = min(candidates) if candidates else self._data_idx
            else:
                candidates = [di for di in self._data_idxs if di <= value]
                value = max(candidates) if candidates else self._data_idx
        if value != self._data_idx:
            self._set_data_idx(value)
        else:
            self._data_idx_spin.blockSignals(True)
            self._data_idx_spin.setValue(self._data_idx)
            self._data_idx_spin.blockSignals(False)

    def _on_hold_series_toggled(self, checked: bool):
        """
        Set whether the series point stays selected across data indices.

        Parameters:
        checked (bool): New state of the Hold Series Point toggle.
        """
        self._hold_series_point = bool(checked)

    def _on_series_combo_changed(self, value: int):
        """
        Select the series point chosen in the series combo box.

        Parameters:
        value (int): New combo index (the series index).
        """
        if value != self._series_idx:
            self._set_series_idx(value)

    def _set_data_idx(self, new_di: int):
        """
        Change the active resonator, load/run data, and refresh the scatter.

        Parameters:
        new_di (int): New data index.
        """
        if not self._confirm_stale_downstream_before_leave():
            self._data_idx_spin.blockSignals(True)
            self._data_idx_spin.setValue(self._data_idx)
            self._data_idx_spin.blockSignals(False)
            return
        self._wait_for_marks(new_di)  # returning to a row still being saved
        self._save_dirty_panels()  # persist results for the outgoing resonator
        old_di, self._data_idx = self._data_idx, new_di
        self._mark_viewed(old_di)  # also saves new_di as the open index
        self._nav_pos = self._data_idxs.index(new_di)
        self._data_idx_spin.blockSignals(True)
        self._data_idx_spin.setValue(new_di)
        self._data_idx_spin.blockSignals(False)
        self._update_res_label()
        self._update_marks_label()
        self._apply_status_label.setText('')

        # Deselect the series point; it is selected again below if it is held.
        held_si = self._series_idx if self._hold_series_point else None
        self._series_idx = None
        self._update_series_combo_selection()

        for panel in self.panels:
            panel.data_idx = new_di
            panel.on_data_idx_changing()
            panel.blank_plots()
            panel._needs_run = False
            panel._dirty = False
            panel._has_run = False
            # Reset status labels when changing data_idx
            if hasattr(panel, '_status_label'):
                panel._status_label.setText('')
            if hasattr(panel, '_marked_bad_label'):
                panel._marked_bad_label.setText('')

        # Silently run (or load) the full pipeline for every series runner at
        # the new data_idx, so the scatter and waterfall are fully populated
        # and the active panels can show results immediately.
        self._ensure_data_idx_initialized(new_di)
        self._update_series_combo_items(new_di)
        self._update_series_scatter()
        self._update_waterfall()
        self._autoscale_all()
        if held_si is not None:
            self._set_series_idx(held_si)
        QtCore.QTimer.singleShot(200, self._prefetch_next)

    def _set_series_idx(self, new_si: int):
        """Change the active series index, swap ARs in panels, and re-run."""
        if not self._confirm_stale_downstream_before_leave():
            self._update_series_combo_selection()
            return
        self._wait_for_marks(self._data_idx)
        # Persist results for the outgoing series point.
        self._save_dirty_panels()
        self._series_idx = new_si
        self._update_series_combo_selection()

        new_AR = self._ARs[new_si]
        for panel in self.panels:
            panel.AR = new_AR
            panel.on_data_idx_changing()

        # Satisfy global prerequisites (e.g. make_fr_spans) for the new AR
        # before running panels.  All panels share the same AR so one pass
        # through the first panel is sufficient.
        if self.panels:
            self.panels[0]._ensure_global_prerequisites()

        self._run_all_panels()
        self._update_selected_marker()

    def _on_scatter_clicked(self, plot_item, spots, ev=None):
        """
        Select a series index by clicking its scatter point. Shift+click
        chooses an x instead (``_on_series_plot_clicked``).
        """
        if not spots or (ev is not None
                         and ev.modifiers() & _Qt.ShiftModifier):
            return
        si = spots[0].data()
        if si is not None:
            self._set_series_idx(int(si))

    # ------------------------------------------------------------------
    # Panel execution
    # ------------------------------------------------------------------

    def _batch_init_all_series(self):
        """
        Silently run or load all pipeline steps for every AR at self._data_idx.

        For each series runner: if ``iq_popt`` already exists in zarr for the
        current data_idx it is loaded as-is; otherwise the full pipeline
        (make_fr_spans → fit_gain → fit_iq) is executed and saved to disk.
        Pre-populates the y-cache so the scatter is fully drawn on startup.
        """
        di = self._data_idx
        self._initialize_all_series_for_data_idx(di)
        self._mark_attempted(int(di))

    def _initialize_all_series_for_data_idx(self, data_idx: int):
        """
        Silently run or load all pipeline steps for every AR at data_idx.

        Runs in a worker thread (``run_responsive``) so the window keeps
        responding while the row is fitted.
        """
        run_responsive(self._initialize_all_series_work, data_idx)

    def _initialize_all_series_work(self, data_idx: int):
        """
        Run or load all pipeline steps for every AR at data_idx (no Qt calls).

        Parameters:
        data_idx (int): Resonator index.
        """
        changed = []
        for si, AR in enumerate(self._ARs):
            if not self._runner_outputs_exist(AR, data_idx):
                changed.append(si)
                try:
                    self._initialize_runner_outputs(AR, data_idx)
                except Exception as exc:
                    print(f"Warning: batch init failed for series AR: {exc}")
        if changed:
            self._forget_values(data_idx, changed)

    def _auto_initialize_all(self):
        """
        Initialize the starting row for every series point, draw the series
        plots, and start the background fitting and prefetching.
        """
        self._batch_init_all_series()
        self._update_series_combo_items(self._data_idx)
        self._update_series_scatter()
        self._update_waterfall()
        self._start_background_initialize_remaining()
        QtCore.QTimer.singleShot(200, self._prefetch_next)

    # ------------------------------------------------------------------
    # Prefetch
    # ------------------------------------------------------------------

    def _prefetch_next(self):
        """
        Pre-compute read-only caches for the next resonator.
        """
        next_pos = self._nav_pos + 1
        if next_pos >= len(self._data_idxs):
            return
        next_di = self._data_idxs[next_pos]
        if next_di == self._prefetched_idx:
            return
        if (self._prefetch_thread is not None
                and self._prefetch_thread.is_alive()
                and self._prefetching_idx == next_di):
            return

        self._prefetching_idx = next_di
        self._prefetch_status_changed.emit(f'\u27f3 prefetch {next_di}')
        ARs = list(self._ARs)
        series_idx = self._series_idx

        def _worker():
            """
            Compute the next row's series values and panel plot data.
            """
            try:
                self._get_x_array(next_di)
                self._get_y_array(next_di)
                if series_idx is not None:
                    # Pass the runner instead of swapping panel.AR, which
                    # the GUI thread may be using
                    for panel in self.panels:
                        panel.prefetch_plot_data(
                            next_di, AR=ARs[series_idx])
                self._prefetched_idx = next_di
                self._prefetch_status_changed.emit(
                    f'\u2713 prefetch {next_di}')
            except Exception as exc:
                self._prefetch_status_changed.emit('')
                print(f'[prefetch] data_idx={next_di} failed: {exc}')

        self._prefetch_thread = threading.Thread(
            target=_worker, daemon=True, name=f'prefetch-{next_di}'
        )
        self._prefetch_thread.start()

    def _on_prefetch_status(self, msg: str):
        """Update the prefetch label on the UI thread via signal."""
        self._prefetch_label.setText(msg)
        if msg.startswith('\u2713'):
            # A bound slot (not a lambda) ties the timer to the label, so it
            # is cancelled if the window is deleted first.
            QtCore.QTimer.singleShot(4000, self._prefetch_label.clear)

    def _save_dirty_panels(self):
        """Save any panels that have unsaved results for the current state."""
        if self._series_idx is None:
            return
        for panel in self.panels:
            if panel._dirty:
                try:
                    panel.save_outputs()
                except Exception as exc:
                    print(f"Auto-save failed for {panel.step_names}: {exc}")

    def closeEvent(self, event):
        """
        Save, record the open data index (not as viewed: the next session
        resumes there), and consolidate storage.

        The background worker is stopped first (it finishes at most its
        current fit), so nothing writes while buffered rows are merged into
        the sharded arrays.

        Parameters:
        event (QCloseEvent): Close event.
        """
        if responsive_busy():
            event.ignore()  # work in progress; close when it has finished
            return
        if not self._confirm_stale_downstream_before_leave():
            event.ignore()
            return
        self._init_all_stop.set()
        self._save_dirty_panels()
        self._save_state()

        dialog = self._make_busy_dialog(
            'Finishing background fit and saving…', 'Closing')
        dialog.show()
        QtWidgets.QApplication.processEvents()
        try:
            # Wait for background threads: the window (and its panels) is
            # deleted right after it closes.
            for thread in (self._init_all_thread, self._prefetch_thread):
                while thread is not None and thread.is_alive():
                    thread.join(timeout=0.05)
                    QtWidgets.QApplication.processEvents()
            self._wait_for_marks(show_dialog=False)
            self._mark_writer.shutdown(wait=True)
            # Merging buffered rows can take a while on a slow drive.
            run_responsive(self._consolidate_storage)
            for AR, original in zip(self._ARs, self._original_write_buffer):
                AR.DS.write_buffer = original
        finally:
            dialog.close()
        QtWidgets.QApplication.instance().removeEventFilter(self)
        super().closeEvent(event)

    def _consolidate_storage(self):
        """
        Merge buffered rows into the sharded zarr arrays for every series
        point.
        """
        for si, AR in enumerate(self._ARs):
            try:
                AR.DS.consolidate_storage()
            except Exception as exc:
                print(f'Warning: consolidating storage for series_idx={si} '
                      f'failed: {exc}. '
                      'Call DS.consolidate_storage() to retry.')

    def _run_all_panels(self):
        """
        Run every panel in order for the selected series point, stopping at
        the first failure, then refresh its scatter point.
        """
        if not self._require_series_point():
            return
        for panel in self.panels:
            ok = panel.run_steps()
            if not ok:
                break
        # Refresh the scatter point for the current series index after running
        self._update_series_point(self._series_idx)

    def _apply_to_all(self):
        """
        Apply the current panel settings to every series index for the current
        data_idx and save results to zarr.

        Each panel's ``get_params_for_step`` is called with the current widget
        state (e.g. span_mult, iq_mask) so the same settings are used for
        every series index.  Results are saved after each series index.
        """
        if self._series_idx is None:
            return
        self._wait_for_marks(self._data_idx)

        di = self._data_idx

        # Snapshot current settings from each panel before iterating.
        # Each entry is a list of (step, params_dict) pairs.
        panel_params = []
        for panel in self.panels:
            step_params = [(step, panel.get_params_for_step(step))
                           for step in panel.steps]
            panel_params.append(step_params)

        total = self._n_series
        errors = []
        for si in range(total):
            self._apply_status_label.setText(f'Applying {si + 1}/{total}…')
            QtWidgets.QApplication.processEvents()
            AR = self._ARs[si]

            def apply(AR=AR):
                """
                Run every panel's steps with the snapshot settings (no Qt
                calls).

                Parameters:
                AR (AnalysisRunner): Runner of the series point.
                """
                for step_params_list in panel_params:
                    for step, params in step_params_list:
                        step_di = (
                            None
                            if step.func_type in ('global', 'global-res')
                            else di
                        )
                        AR.execute_step(
                            step, data_idx=step_di,
                            user_params=params, save=True,
                        )

            try:
                run_responsive(apply)
            except Exception as exc:
                errors.append((si, exc))
                print(f'Apply to all: error at series_idx={si}: {exc}')

        # Drop this row's cached values so the scatter refreshes.
        self._forget_values(di)
        self._update_series_scatter(rescale=True)

        # The selected point's outputs were just recomputed and saved, so
        # show them in its panels
        for panel in self.panels:
            panel._has_run = True
            panel._needs_run = False
            panel._dirty = False
            try:
                panel.refresh_plots()
            except Exception as exc:
                print(f'Apply to all: redrawing {panel.step_names} '
                      f'failed: {exc}')

        if errors:
            self._apply_status_label.setText(
                f'Done with {len(errors)} error(s)'
            )
        else:
            self._apply_status_label.setText(f'Applied to all {total} ✓')

    def _run_panel_by_index(self, index: int):
        """
        Run only the panel at position ``index`` (0-based).

        Parameters:
        index (int): Panel position.
        """
        if index >= len(self.panels) or not self._require_series_point():
            return
        self._wait_for_marks(self._data_idx)
        self.panels[index].run_current()

    def _run_through_panel(self, index: int):
        """
        Run the panel at position ``index`` and every panel after it.

        Parameters:
        index (int): Position of the first panel to run (0-based).
        """
        if not self._require_series_point():
            return
        self._wait_for_marks(self._data_idx)
        for panel in self.panels[index:]:
            panel.prepare_run()
            if hasattr(panel, '_status_label'):
                panel._status_label.setText('Running…')
                QtWidgets.QApplication.processEvents()
            ok = panel.run_steps()
            if ok:
                if hasattr(panel, '_status_label'):
                    panel._status_label.setText('Done ✓')
            else:
                break
        self._update_series_point(self._series_idx)

    def _on_panel_marked_bad(self, source_panel):
        """
        Mark every panel after ``source_panel`` bad for the shown series
        point, then refresh it on the series plot.

        Parameters:
        source_panel (StepPanel): Panel the user marked bad.
        """
        try:
            src_idx = self.panels.index(source_panel)
        except ValueError:
            return
        for panel in self.panels[src_idx + 1:]:
            panel.mark_bad_after(source_panel)
        if self._series_idx is not None:
            self._update_series_point(self._series_idx)

    def _on_panel_rerun(self, source_panel):
        """
        Mark downstream panels stale, then refresh the current series point.

        Parameters:
        source_panel (StepPanel): Panel that was rerun.
        """
        try:
            src_idx = self.panels.index(source_panel)
        except ValueError:
            return
        for panel in self.panels[src_idx + 1:]:
            panel.mark_stale()
        if self._series_idx is not None:
            self._update_series_point(self._series_idx)

    def _mark_all_bad(self):
        """
        Mark every panel's outputs as NaN, clear their plots, and refresh
        the scatter.
        """
        self._wait_for_marks(self._data_idx)
        for panel in self.panels:
            panel._write_nan_outputs(redraw=False)
            panel.blank_plots()
        if self._series_idx is not None:
            self._update_series_point(self._series_idx)

    def _mark_all_series_bad(self):
        """
        Mark every panel's outputs as NaN for all series points at the
        current data_idx, after asking whether to keep the resonator (at
        the fallback value, with a note) or remove it from the tuned set
        (marked bad in the store's tone marks), ``_ask_all_bad``.
        """
        choice, text = self._ask_all_bad()
        if choice is None:
            return
        self._mark_series_bad(range(self._n_series))
        if choice == 'remove':
            self._record('bad', text or 'every fit point marked bad',
                         'global')
        elif text:
            self._record('note', text)
        self._update_marks_label()

    def _ask_all_bad(self):
        """
        Ask whether to keep or remove the resonator whose fit points are
        all being marked bad (``marks.ask_all_bad``).

        Returns:
        choice (str or None): 'keep', 'remove', or None if cancelled.
        text (str): the note or reason.
        """
        return _marks.ask_all_bad(
            self, f'Mark every point of res {self._res_idx()} bad')

    def _toggle_tone_bad(self):
        """
        Mark the current resonator bad (``_mark_tone_bad``), or clear
        its mark when it is marked already (the B key).
        """
        root, stage = _marks.registry(getattr(self._ARs[0].DS, 'root', None))
        if _marks.current_reason(root, self._res_idx(), stage) is None:
            self._mark_tone_bad()
            return
        if self._record('clear', ''):
            self._apply_status_label.setText('Bad mark cleared')
        self._update_marks_label()

    def _mark_tone_bad(self):
        """
        Record the current resonator as bad in the store's tone marks,
        with a reason (the Mark Tone Bad button, B, M or Ctrl+M). It is
        then removed from the tuned set.
        """
        reason, scope = _marks.reason_and_scope(self._ask_reason(),
                                                'global')
        if reason is None:
            return
        if self._record('bad', reason, scope):
            self._apply_status_label.setText('Tone marked bad')
        else:
            self._apply_status_label.setText('No tone marks (no store)')
        self._update_marks_label()

    def _ask_reason(self):
        """
        Ask why the current resonator is bad (``marks.ask_reason``),
        and whether the mark is global (default: the tuned set and
        everything after leave the tone out) or local.

        Returns:
        choice (tuple or None): (reason, scope), or None if cancelled.
        """
        root, stage = _marks.registry(getattr(self._ARs[0].DS, 'root', None))
        return _marks.ask_reason(
            self, f'Mark res {self._res_idx()} bad', scope = 'global',
            current = _marks.current_reason(root, self._res_idx(), stage))

    def _update_marks_label(self):
        """
        Show the current tone's marks (bad with its reason, notes) from
        the store's tone marks.
        """
        if not hasattr(self, '_marks_label'):
            return
        root, stage = _marks.registry(getattr(self._ARs[0].DS, 'root', None))
        self._marks_label.setText(
            _marks.mark_label(root, self._res_idx(), stage))

    def _add_note(self):
        """
        Record a note on the current resonator in the store's tone marks
        (the Add Note button, N, T or Ctrl+T). The tone is kept.
        """
        note = self._ask_note()
        if note and self._record('note', note):
            self._apply_status_label.setText('Note saved')
            self._update_marks_label()

    def _ask_note(self):
        """
        Ask for a note on the current resonator (``marks.ask_note``).

        Returns:
        note (str or None): the note, or None if cancelled.
        """
        return _marks.ask_note(self, f'Note on res {self._res_idx()}')

    def _res_idx(self):
        """
        Return the current resonator's index in the store's resonator
        list.

        Returns:
        res_idx (int or None): the index, or None if the datasets have
            none.
        """
        try:
            return int(np.asarray(self._ARs[0].DS.res_idxs[:])[self._data_idx])
        except Exception:
            return None

    def _record(self, kind, text, scope = None):
        """
        Write a mark on the current resonator to the store's tone marks
        (``marks.record``), if the datasets are in a store.

        Parameters:
        kind (str): 'bad', 'note' or 'clear'.
        text (str): the reason or note.
        scope (str or None): 'global' or 'local'. Default None: the
            stage's default (global).

        Returns:
        written (bool): True if an entry was written.
        """
        root, stage = _marks.registry(getattr(self._ARs[0].DS, 'root', None))
        return _marks.record(root, self._res_idx(), kind, text, stage,
                             scope)

    def _mark_bad_above(self):
        """
        Mark the selected series point and every point with a larger x as bad.

        Uses the x values on the series scatter for the current data_idx.
        Points whose x is unavailable are left alone. Does nothing (and says
        so in the status label) if no series point is selected.
        """
        if self._series_idx is None:
            self._apply_status_label.setText('Select a series point first')
            return
        x = self._get_x_array(self._data_idx)
        x_sel = x[self._series_idx]
        series_idxs = [
            si for si in range(self._n_series)
            if si == self._series_idx or (np.isfinite(x[si]) and x[si] > x_sel)
        ]
        self._mark_series_bad(series_idxs)

    def _mark_series_bad(self, series_idxs):
        """
        Mark every panel's outputs as NaN for some series points at the
        current data_idx.

        The marks take effect in memory at once (plots and scatter update
        immediately), and are saved to zarr by a background writer, so the
        user can move on. They must be saved now rather than with the
        panels, since only the selected point's panels are saved when
        leaving. Anything that uses this row again (running a panel,
        selecting a point, returning to it, closing) first waits for its
        saves to finish. Progress is shown in the status label.

        Parameters:
        series_idxs (iterable of int): Series indices to mark bad.
        """
        di = self._data_idx
        series_idxs = list(series_idxs)
        old_AR = self.panels[0].AR
        old_flags = [(p._dirty, p._has_run, p._needs_run) for p in self.panels]
        total = len(series_idxs)
        # Every panel writes its bad outputs, so earlier panels needn't
        # delete later panels' outputs first. (The names don't depend on the
        # series point.)
        written = set().union(*(panel._nan_outputs() for panel in self.panels))
        jobs = []
        for si in series_idxs:
            AR = self._ARs[si]
            for panel in self.panels:
                panel.AR = AR
            for panel in self.panels:
                job = panel._store_nan_outputs(save=True, keep=written)
                if job is not None:
                    jobs.append((si, job))
        # Show the selected point again (blank if it was marked, or if
        # nothing is selected).
        for panel, flags in zip(self.panels, old_flags):
            panel.AR = old_AR
            if (self._series_idx is not None
                    and self._series_idx not in series_idxs):
                # The shown point wasn't marked: keep its unsaved/stale state.
                panel._dirty, panel._has_run, panel._needs_run = flags
            if self._series_idx is None or self._series_idx in series_idxs:
                panel.blank_plots()
            elif panel._outputs_exist():
                panel.refresh_plots()
            else:
                panel.blank_plots()
        # Drop these points' cached values so the scatter refreshes
        self._forget_values(di, series_idxs)
        self._update_series_scatter(rescale=True)
        self._apply_status_label.setText(
            f'Marked {total} series point(s) bad, saving…')
        # Last, so a save that finishes at once (its callback then runs here)
        # reports after the label above.
        future = self._mark_writer.submit(self._save_marks, jobs)
        self._pending_marks.setdefault(di, []).append(future)
        future.add_done_callback(
            lambda _f, di=di: self._marks_saved.emit(f'{di}'))

    @staticmethod
    def _save_marks(jobs):
        """
        Run the zarr side of some bad marks (in the background writer).

        Parameters:
        jobs (list of (int, NanOutputsWrite)): Series index and job.

        Returns:
        errors (list of str): One message per failed job.
        """
        errors = []
        for si, job in jobs:
            try:
                job.run()
            except Exception as exc:
                errors.append(f'series_idx={si}: {exc}')
                print(f'Saving bad mark failed for series_idx={si}, '
                      f'data_idx={job.rows}: {exc}')
        return errors

    def _on_marks_saved(self, data_idx_text: str):
        """
        Report finished bad-mark saves (on the UI thread).

        Parameters:
        data_idx_text (str): Row whose save finished.
        """
        di = int(data_idx_text)
        if di not in self._pending_marks:
            return  # already reported by _wait_for_marks
        futures = self._pending_marks[di]
        if any(not f.done() for f in futures):
            return
        errors = [e for f in futures for e in f.result()]
        self._pending_marks.pop(di, None)
        if errors:
            self._apply_status_label.setText(
                f'Saving bad marks for data_idx {di} failed '
                f'({len(errors)}); see console')
        elif not any(self._pending_marks.values()):
            self._apply_status_label.setText('Bad marks saved \u2713')

    def _wait_for_marks(self, data_idx=None, show_dialog=True):
        """
        Wait until pending bad-mark saves finish.

        Parameters:
        data_idx (int or None): Row to wait for. None (default) waits for
            every row.
        show_dialog (bool): If True (default), show a busy dialog while
            waiting.
        """
        rows = (list(self._pending_marks) if data_idx is None
                else [int(data_idx)])
        futures = [f for di in rows for f in self._pending_marks.get(di, [])]
        if not all(f.done() for f in futures):
            dialog = (
                self._make_busy_dialog('Saving bad marks\u2026', 'Saving')
                if show_dialog else None)
            if dialog is not None:
                dialog.show()
            try:
                while not all(f.done() for f in futures):
                    concurrent.futures.wait(futures, timeout=0.05)
                    QtWidgets.QApplication.processEvents()
            finally:
                if dialog is not None:
                    dialog.close()
        # The done signals may not be delivered yet; report the rows now.
        for di in rows:
            self._on_marks_saved(f'{di}')

    def _runner_outputs_exist(self, AR, data_idx: int) -> bool:
        """
        Return True when the final analysis-step outputs already exist for
        data_idx.

        Parameters:
        AR (AnalysisRunner): Runner for one series index.
        data_idx (int): Resonator index.

        Returns:
        exist (bool): True if every output of the last step is available.
        """
        if not getattr(AR, 'path', None):
            return False
        final_step = AR.path[-1]['task']
        for name in final_step.return_names:
            try:
                attr = getattr(AR.DS, name)
                value = attr[data_idx]
                if value is None:
                    return False
            except Exception:
                return False
        return True

    def _saved_output_rows(self, AR):
        """
        Return which rows have the final analysis-step outputs saved.

        Parameters:
        AR (AnalysisRunner): Runner for one series index.

        Returns:
        mask (np.ndarray or None): Boolean array of length ``nrows``, or None
            if it can't be determined (callers then check rows one at a
            time).
        """
        try:
            final_step = AR.path[-1]['task']
            masks = [AR.DS.saved_row_mask(name)
                     for name in final_step.return_names]
        except Exception:
            return None
        if not masks or not all(isinstance(mask, np.ndarray)
                                for mask in masks):
            return None
        return np.logical_and.reduce(masks)

    def _all_series_outputs_exist(self, data_idx: int) -> bool:
        """
        Return True when every series runner already has final outputs for
        data_idx.

        Parameters:
        data_idx (int): Resonator index.

        Returns:
        exist (bool): True if every series point's outputs exist.
        """
        return all(self._runner_outputs_exist(AR, data_idx)
                   for AR in self._ARs)

    def _default_iq_mask(self, AR, data_idx):
        """
        Return a row's default IQ fit mask, for ``IQFitPanel.default_iq_mask``.

        Parameters:
        AR (AnalysisRunner): Runner of the series point shown.
        data_idx (int): Row.

        Returns:
        mask (np.ndarray of bool): ``nearby_tone_iq_mask(AR.DS, data_idx)``.
        """
        return nearby_tone_iq_mask(AR.DS, data_idx)

    def _initialize_runner_outputs(self, AR, data_idx: int):
        """
        Ensure global-prefix analysis steps exist once, then run the per-row
        suffix.

        With ``mask_nearby_tones``, ``fit_iq`` runs with the row's default
        mask (``nearby_tone_iq_mask``) instead of the YAML ``iq_mask``.

        Parameters:
        AR (AnalysisRunner): Runner for one series index.
        data_idx (int): Resonator index.

        Raises:
        RuntimeError: If a step fails for the row.
        """
        step_start_idx = self._global_prefix_length(AR)
        for step_dict in AR.path[:step_start_idx]:
            step = step_dict['task']
            step_data_idx = None if step.func_type == 'global' else data_idx
            if self._step_outputs_exist(AR, step, data_idx=step_data_idx):
                continue
            AR.execute_step(step, data_idx=None, save=True)

        if step_start_idx >= len(AR.path):
            return
        names = [step_dict['task'].name for step_dict in AR.path]
        fit_idx = names.index('fit_iq') if 'fit_iq' in names else None
        if (not self._mask_nearby_tones or fit_idx is None
                or fit_idx < step_start_idx):
            AR.execute_path(data_idx=data_idx, step_start_idx=step_start_idx,
                            save=True, verbose=False)
            return
        if fit_idx > step_start_idx:
            AR.execute_path(data_idx=data_idx, step_start_idx=step_start_idx,
                            step_end_idx=fit_idx, save=True, verbose=False)
        step_dict = AR.path[fit_idx]
        params = dict(step_dict.get('params', {}) or {})
        params['iq_mask'] = nearby_tone_iq_mask(AR.DS, data_idx)
        AR.execute_step(step_dict['task'], data_idx=data_idx,
                        user_params=params, save=True)
        failures = AR._last_failures or {}
        if failures:
            raise RuntimeError(f"Step 'fit_iq' failed for data_idx "
                               f"{data_idx}:\n{failures[min(failures)]}")
        if fit_idx + 1 < len(AR.path):
            AR.execute_path(data_idx=data_idx, step_start_idx=fit_idx + 1,
                            save=True, verbose=False)

    def _start_background_initialize_remaining(self):
        """
        Initialize every unattempted entry of ``data_idxs`` in the background
        using worker ARs.

        Rows after the current position are done first (in navigation order),
        then rows before it. Whether outputs already exist is checked in the
        worker thread, so the UI isn't blocked scanning zarr. If the worker is
        running and a restart was requested (the plotted quantities changed),
        it starts another pass when the current one ends.
        """
        if not self._background_fitting:
            return
        if (self._init_all_thread is not None
                and self._init_all_thread.is_alive()):
            if self._restart_background:
                # The worker may already be past its restart check; try again.
                QtCore.QTimer.singleShot(
                    500, self._start_background_initialize_remaining)
            return

        self._restart_background = False
        remaining = self._remaining_rows()
        if not remaining:
            return

        self._init_all_stop.clear()

        def _worker():
            """
            Build the worker runners once, then process the remaining rows,
            repeating while restarts are requested.
            """
            try:
                if self._worker_ars is None:
                    self._worker_ars = self._make_worker_ars()
                rows = remaining
                while True:
                    self._restart_background = False
                    self._initialize_remaining_data_indices(
                        self._worker_ars, rows)
                    if (self._init_all_stop.is_set()
                            or not self._restart_background):
                        break
                    rows = self._remaining_rows()
            except Exception as exc:
                print(f'[init-all] stopped: {type(exc).__name__}: {exc}')

        self._init_all_thread = threading.Thread(
            target=_worker,
            daemon=True,
            name='series-init-all',
        )
        self._init_all_thread.start()

    def _remaining_rows(self) -> list:
        """
        Return the rows the background worker still has to process.

        Returns:
        rows (list of int): Rows of ``data_idxs`` that aren't pre-fitted, lack
            an xy fit, or (with ``precompute_values``) lack values for the
            current quantities. Rows after the current position come first.
        """
        pos = self._nav_pos
        ordered = self._data_idxs[pos + 1:] + self._data_idxs[:pos]
        # Also revisit pre-fitted rows that still lack an xy fit (e.g. the
        # fit was added or overwritten after they were pre-fitted).
        xy_fitted = (self._xy_store.fitted_rows()
                     if self._xy_store is not None else None)
        return [
            di for di in ordered
            if di not in self._initialized_data_idxs
            or (xy_fitted is not None and not xy_fitted[di])
            or self._row_values_missing(di)
        ]

    def _row_values_missing(self, data_idx: int) -> bool:
        """
        Check whether a row still needs precomputed values.

        Parameters:
        data_idx (int): Resonator index.

        Returns:
        missing (bool): True if ``precompute_values`` is set and the current x
            or y of any series isn't in the value cache.
        """
        if not self._precompute_values:
            return False
        di = int(data_idx)
        return any(
            (key, si, di) not in self._values
            for key in (self._x_key, self._y_key)
            for si in range(self._n_series)
        )

    def _compute_row_values(self, worker_ars, data_idx: int, store: bool):
        """
        Compute the plotted x and y of every series point from the worker
        runners.

        Parameters:
        worker_ars (list of AnalysisRunner): One worker runner per series
            point.
        data_idx (int): Resonator index, pre-fitted for every series point.
        store (bool): If True, save the values to the value cache
            (overwriting older ones), unless the quantities changed meanwhile.

        Returns:
        x, y (np.ndarray): Values per series point (NaN if unavailable).
        """
        di = int(data_idx)
        keys = (self._x_key, self._y_key)
        x = np.array([_nan_if_none(self._series_x(si, ar, di))
                      for si, ar in enumerate(worker_ars)])
        y = np.array([self._series_y(si, ar, di)
                      for si, ar in enumerate(worker_ars)])
        if store and keys == (self._x_key, self._y_key):
            for si in range(len(worker_ars)):
                self._values[(keys[0], si, di)] = x[si]
                self._values[(keys[1], si, di)] = y[si]
        return x, y

    def _make_worker_ars(self):
        """
        Build background worker runners: one per series point, on a copy of
        that point's DataSet, so the worker doesn't share in-memory state with
        the UI.

        Returns:
        worker_ars (list of AnalysisRunner): One worker runner per series point,
            using the analysis definition embedded by the UI runner.
        """
        return [AnalysisRunner(AR.DS.copy()) for AR in self._ARs]

    def _initialize_remaining_data_indices(self, worker_ars, data_indices):
        """
        Synchronously initialize remaining resonators for all series runners.

        A failure for one (row, series) is printed and skipped rather than
        stopping the loop. The stop flag is checked before each series point,
        so a stop request waits for at most one fit. A row is marked
        attempted only once every series point has been tried. Then its
        plotted values are computed (with ``precompute_values``), its xy fit
        (if any) is computed and saved, and its cached per-row data is
        released so memory doesn't grow over the session. Rows attempted
        earlier only get the values and xy fit they lack.

        Parameters:
        worker_ars (list of AnalysisRunner): One worker runner per series
            point.
        data_indices (list of int): Rows to initialize, in order.
        """
        # One zarr read per series point says which rows are already fitted.
        done_masks = [self._saved_output_rows(ar) for ar in worker_ars]
        xy_fitted = (self._xy_store.fitted_rows()
                     if self._xy_store is not None else None)
        for di in data_indices:
            di = int(di)
            if self._init_all_stop.is_set():
                self._init_all_current_di = None
                return
            fitted_now = di not in self._initialized_data_idxs
            if fitted_now:
                self._init_all_current_di = di
                for si, ar in enumerate(worker_ars):
                    if self._init_all_stop.is_set():
                        self._init_all_current_di = None
                        return
                    done = done_masks[si]
                    if done is not None and done[di]:
                        continue
                    if done is None and self._runner_outputs_exist(ar, di):
                        continue
                    try:
                        self._initialize_runner_outputs(ar, di)
                    except Exception as exc:
                        print(f'[init-all] data_idx={di}, series_idx={si} '
                              'failed: '
                              f'{type(exc).__name__}: {exc}')
                self._mark_attempted(di)
            need_values = self._precompute_values and (
                fitted_now or self._row_values_missing(di))
            need_fit = self._xy_fit is not None and (
                fitted_now or xy_fitted is None or not xy_fitted[di])
            if need_values or need_fit:
                try:
                    x, y = self._compute_row_values(worker_ars, di,
                                                    store=need_values)
                except Exception as exc:
                    print(f'[init-all] values for data_idx={di} failed: '
                          f'{type(exc).__name__}: {exc}')
                    x = y = None
                if need_fit and x is not None:
                    self._fit_xy_in_background(worker_ars, di, x, y)
            if fitted_now or need_values:
                for ar in worker_ars:
                    try:
                        ar.release_rows(di)
                    except Exception:
                        pass
        self._init_all_current_di = None

    def _ensure_data_idx_initialized(self, data_idx: int):
        """
        Ensure that data_idx has been fully initialized before the user
        edits it.

        Rows that were already attempted (including ones whose fits failed)
        are not fitted again, so revisiting a bad resonator doesn't block.

        Parameters:
        data_idx (int): Row to initialize.
        """
        di = int(data_idx)
        if di in self._initialized_data_idxs:
            return
        if self._all_series_outputs_exist(di):
            self._mark_attempted(di)
            return

        self._init_all_stop.set()
        dialog = self._make_fitting_dialog(di)
        dialog.show()
        QtWidgets.QApplication.processEvents()
        try:
            if (self._init_all_thread is not None
                    and self._init_all_thread.is_alive()):
                while self._init_all_thread.is_alive():
                    self._init_all_thread.join(timeout=0.05)
                    QtWidgets.QApplication.processEvents()
            self._initialize_all_series_for_data_idx(di)
            self._mark_attempted(di)
        finally:
            dialog.close()
            self._init_all_stop.clear()
            self._start_background_initialize_remaining()

    def _make_fitting_dialog(self, data_idx: int):
        """
        Create a simple modal progress dialog for synchronous row
        initialization.

        Parameters:
        data_idx (int): Row being fitted.

        Returns:
        dialog (QProgressDialog): The dialog, not yet shown.
        """
        return self._make_busy_dialog(
            f'Fitting data_idx {data_idx} across all series points…',
            'Initializing Series'
        )

    def _make_busy_dialog(self, text: str, title: str):
        """
        Create a modal busy dialog with no cancel or close button.

        Parameters:
        text (str): Message shown in the dialog.
        title (str): Window title.

        Returns:
        dialog (QProgressDialog): The dialog, not yet shown.
        """
        dialog = QtWidgets.QProgressDialog(text, None, 0, 0, self)
        dialog.setWindowTitle(title)
        dialog.setCancelButton(None)
        dialog.setMinimumDuration(0)
        dialog.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
        flags = dialog.windowFlags()
        flags &= ~QtCore.Qt.WindowType.WindowCloseButtonHint
        flags &= ~QtCore.Qt.WindowType.WindowContextHelpButtonHint
        dialog.setWindowFlags(flags)
        return dialog

    def _global_prefix_length(self, AR) -> int:
        """
        Return the number of leading analysis steps with global/global-res
        func_type.

        Parameters:
        AR (AnalysisRunner): Runner whose path is checked.

        Returns:
        prefix_len (int): Number of leading global steps.
        """
        if not getattr(AR, 'path', None):
            return 0
        prefix_len = 0
        for step_dict in AR.path:
            if step_dict['task'].func_type not in ('global', 'global-res'):
                break
            prefix_len += 1
        return prefix_len

    def _step_outputs_exist(self, AR, step, data_idx):
        """
        Return True when every output for step already exists for the
        requested scope.

        Parameters:
        AR (AnalysisRunner): Runner whose DataSet is checked.
        step (plStep): The step.
        data_idx (int or None): Row to check; None for global steps.

        Returns:
        exist (bool): True if every output of the step is available.
        """
        for name in step.return_names:
            try:
                attr = getattr(AR.DS, name)
                if step.func_type == 'global':
                    _ = attr
                    continue
                if data_idx is None:
                    return False
                _ = attr[data_idx]
            except Exception:
                return False
        return True

    def _stale_panels_after(self, source_panel=None):
        """
        Return downstream panels whose outputs were invalidated and not rerun.
        """
        start_index = 0
        if source_panel is not None:
            try:
                start_index = self.panels.index(source_panel) + 1
            except ValueError:
                start_index = 0
        return [panel for panel in self.panels[start_index:]
                if getattr(panel, '_needs_run', False)]

    def _confirm_stale_downstream_before_leave(self):
        """
        Ask before leaving the current state while downstream panels remain
        stale.

        Returns:
        proceed (bool): True if no panel is stale or the user chose to
            leave anyway.
        """
        stale = self._stale_panels_after()
        if not stale:
            return True
        names = ', '.join(' + '.join(panel.step_names) for panel in stale)
        reply = QtWidgets.QMessageBox.question(
            self,
            'Panels Need Run',
            'Earlier panel changes invalidated later panel outputs for the '
            'current selection.\n\n'
            f'Panels needing a rerun: {names}\n\nLeave anyway?',
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        return reply == QtWidgets.QMessageBox.StandardButton.Yes

    def _confirm_stale_downstream_before_save(self, source_panel):
        """
        Ask before saving when later panels remain stale.
        """
        stale = self._stale_panels_after(source_panel)
        if not stale:
            return True
        names = ', '.join(' + '.join(panel.step_names) for panel in stale)
        reply = QtWidgets.QMessageBox.question(
            self,
            'Downstream Panels Need Run',
            'Saving now will keep later panel outputs missing for the '
            'current series selection.\n\n'
            f'Panels needing a rerun: {names}\n\nContinue saving?',
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        return reply == QtWidgets.QMessageBox.StandardButton.Yes

    def _autoscale_all(self):
        """
        Auto-range every panel's plots and the series and waterfall plots.
        """
        for panel in self.panels:
            panel.autoscale_plots()
        self._rescale_series()
        self._plot_waterfall.autoRange()

    def _rescale_series(self):
        """
        Fit the series plot to its data; with ``y_range`` the y axis
        stays on that range (a 5% margin each side) whatever the data.
        """
        self._plot_series.autoRange()
        if self._y_range is not None:
            lo, hi = self._y_range
            pad = 0.05 * (hi - lo)
            self._plot_series.setYRange(lo - pad, hi + pad, padding = 0)

    # ------------------------------------------------------------------
    # Series plot
    # ------------------------------------------------------------------

    def _get_x_value(self, series_idx: int, data_idx: int):
        """Return the x value for (series_idx, data_idx), or None on failure."""
        return self._series_x(series_idx, self._ARs[series_idx], data_idx)

    def _series_x(self, series_idx: int, AR, data_idx: int):
        """
        Return the plotted x of one series point and resonator.

        Parameters:
        series_idx (int): Series index.
        AR (AnalysisRunner): That series point's runner (UI or worker).
        data_idx (int): Resonator index.

        Returns:
        x (float or None): The fixed series value if x is a ``SeriesValues``,
            else the value read from ``AR``; None if unavailable.
        """
        if isinstance(self._x_getter, SeriesValues):
            value = self._x_getter.value(series_idx)
            return None if np.isnan(value) else value
        return self._x_of(AR, data_idx)

    def _series_y(self, series_idx: int, AR, data_idx: int) -> float:
        """
        Return the plotted y of one series point and resonator.

        Parameters:
        series_idx (int): Series index.
        AR (AnalysisRunner): That series point's runner (UI or worker).
        data_idx (int): Resonator index.

        Returns:
        y (float): The fixed series value if y is a ``SeriesValues``, else the
            value read from ``AR``; NaN if unavailable.
        """
        if isinstance(self._y_func, SeriesValues):
            return self._y_func.value(series_idx)
        return self._y_of(AR, data_idx)

    def _x_of(self, AR, data_idx: int):
        """
        Return the series-plot x value of one runner at a data index.

        Parameters:
        AR (AnalysisRunner): Runner for one series index (UI or worker).
        data_idx (int): Resonator index.

        Returns:
        x (float or None): The current x quantity (by default
            ``AR.DS.<x_param_name>[data_idx]``), or None if it is unavailable
            or not finite.
        """
        try:
            return self._x_getter(AR, data_idx)
        except Exception:
            return None

    def _cached_value(self, key, series_idx: int, data_idx: int, compute):
        """
        Return a plotted value from the value cache, computing it if needed.

        NaN results are only cached once the row has been pre-fitted for
        every series point; before that, a NaN may just mean "not fitted yet".

        Parameters:
        key (str): Quantity key.
        series_idx (int): Series index.
        data_idx (int): Resonator index.
        compute (callable): ``compute()`` returning the value as a float.

        Returns:
        value (float): The value (NaN if unavailable).
        """
        cache_key = (key, int(series_idx), int(data_idx))
        if cache_key in self._values:
            return self._values[cache_key]
        value = compute()
        if np.isfinite(value) or int(data_idx) in self._initialized_data_idxs:
            self._values[cache_key] = value
        return value

    def _forget_values(self, data_idx: int, series_idxs=None):
        """
        Drop cached plotted values of a resonator whose fits changed.

        Parameters:
        data_idx (int): Resonator index.
        series_idxs (iterable of int or None): Series points to drop. None
            (default) drops every series point.
        """
        di = int(data_idx)
        chosen = set(range(self._n_series) if series_idxs is None
                     else (int(s) for s in series_idxs))
        for cache_key in [k for k in list(self._values)
                          if k[2] == di and k[1] in chosen]:
            self._values.pop(cache_key, None)
        for cache in (self._x_cache, self._y_cache):
            if di in cache:
                for si in chosen:
                    cache[di][si] = np.nan

    def _get_x_array(self, data_idx: int) -> np.ndarray:
        """
        Return x values for all series indices at ``data_idx``.

        Parameters:
        data_idx (int): Resonator index.

        Returns:
        x (np.ndarray): One x per series index (NaN if unavailable).
        """
        if data_idx not in self._x_cache:
            self._x_cache[data_idx] = np.full(self._n_series, np.nan)
        x = self._x_cache[data_idx]
        for i in range(self._n_series):
            if np.isnan(x[i]):
                x[i] = self._cached_value(
                    self._x_key, i, data_idx,
                    lambda i=i: _nan_if_none(self._get_x_value(i, data_idx)))
        return x

    def _get_y_value(self, series_idx: int, data_idx: int) -> float:
        """Return the y value for (series_idx, data_idx), or NaN on failure."""
        return self._series_y(series_idx, self._ARs[series_idx], data_idx)

    def _y_of(self, AR, data_idx: int) -> float:
        """
        Return the series-plot y value of one runner at a data index.

        Parameters:
        AR (AnalysisRunner): Runner for one series index (UI or worker).
        data_idx (int): Resonator index.

        Returns:
        y (float): ``y_func(AR, data_idx)``, or NaN if it is unavailable.
        """
        try:
            val = self._y_func(AR, data_idx)
            return np.nan if val is None else float(val)
        except Exception:
            return np.nan

    def _get_y_array(self, data_idx: int) -> np.ndarray:
        """
        Return y values for all series indices at *data_idx*.

        Values already in the cache are returned as-is; NaN slots are filled
        from the value cache or by calling ``y_func``.
        """
        if data_idx not in self._y_cache:
            self._y_cache[data_idx] = np.full(self._n_series, np.nan)
        y = self._y_cache[data_idx]
        for i in range(self._n_series):
            if np.isnan(y[i]):
                y[i] = self._cached_value(
                    self._y_key, i, data_idx,
                    lambda i=i: self._get_y_value(i, data_idx))
        return y

    def _update_series_point(self, series_idx: int):
        """
        Recompute x and y for ``series_idx`` at the current data_idx, and
        rescale.

        Parameters:
        series_idx (int): Series index.
        """
        di = self._data_idx
        self._forget_values(di, [series_idx])
        for cache in (self._x_cache, self._y_cache):
            if di not in cache:
                cache[di] = np.full(self._n_series, np.nan)
        x = _nan_if_none(self._get_x_value(series_idx, di))
        y = self._get_y_value(series_idx, di)
        self._x_cache[di][series_idx] = x
        self._y_cache[di][series_idx] = y
        self._values[(self._x_key, series_idx, di)] = x
        self._values[(self._y_key, series_idx, di)] = y
        self._update_series_scatter(rescale=True)

    def set_quantities(self, x_key, x_getter, x_name, y_key, y_getter, y_name):
        """
        Change what the series plot shows on x and y, and redraw it.

        Values already computed for a quantity are kept, so switching back is
        instant. With ``precompute_values``, the background worker then
        computes the new quantities for every resonator.

        Parameters:
        x_key, y_key (str): Unique keys of the quantities (for caching).
        x_getter, y_getter (callable or SeriesValues): ``getter(AR,
            data_idx)`` returning a float, or None if unavailable; or one
            fixed value per series point.
        x_name, y_name (str): Axis labels.

        Raises:
        ValueError: If series values don't have one entry per series point.
        """
        _check_series_values(x_getter, self._n_series)
        _check_series_values(y_getter, self._n_series)
        self._x_key, self._x_getter, self._x_name = x_key, x_getter, x_name
        self._y_key, self._y_func, self._y_name = y_key, y_getter, y_name
        self._x_cache.clear()
        self._y_cache.clear()
        self._plot_series.setLabel('bottom', x_name)
        self._plot_series.setLabel('left', y_name)
        self._series_combo_label.setText(f'series index, {x_name}:')
        self._update_series_combo_items(self._data_idx)
        self._update_series_scatter()
        self._rescale_series()
        if self._precompute_values or self._xy_fit is not None:
            self._restart_background = True
            self._start_background_initialize_remaining()

    def _update_series_scatter(self, rescale=False):
        """
        Redraw all scatter points for the current data_idx.

        Parameters:
        rescale (bool): If True, auto-range the series plot afterwards. Refits
            (running a panel, Shift+A, marking bad) pass True, so the axes
            follow the new values. False (default) keeps the user's zoom.
        """
        x = self._get_x_array(self._data_idx)
        y = self._get_y_array(self._data_idx)
        coords = [self._plot_coords(xi, yi) for xi, yi in zip(x, y)]
        ys = [c[1] for c in coords if c is not None]
        mid = (min(ys) + max(ys)) / 2 if ys else 0.
        for i, (xi, c, si_item) in enumerate(zip(x, coords,
                                                 self._scatter_items)):
            if c is not None:
                r, g, b = _series_color(i, self._n_series)
                si_item.setData([c[0]], [c[1]], data=[i], symbol='o',
                                pen=pg.mkPen(None),
                                brush=pg.mkBrush(r, g, b, 200))
                continue
            # No y (marked bad, or not fit): an X at mid-height, so the
            # point can still be found and clicked
            cx = self._plot_coords(xi, 1.)
            if cx is None:
                si_item.setData([], [])
            else:
                si_item.setData([cx[0]], [mid], data=[i], symbol='x',
                                pen=pg.mkPen(fg(), width=2),
                                brush=pg.mkBrush(0, 0, 0, 0))
        self._update_selected_marker()
        self._refresh_xy_fit()
        if rescale:
            self._rescale_series()

    def _plot_coords(self, x, y):
        """
        Map a data point to series-plot coordinates.

        pyqtgraph's ScatterPlotItem ignores the plot's log mode, so on a log
        axis the point is placed at log10 of its value.

        Parameters:
        x, y (float): Data values.

        Returns:
        coords (tuple of float or None): ``(x, y)`` in plot coordinates, or
            None if the point can't be drawn (NaN, or <= 0 on a log axis).
        """
        if getattr(self, '_plot_series', None) is None:
            return None
        ctrl = self._plot_series.ctrl
        coords = []
        for value, log in ((x, ctrl.logXCheck.isChecked()),
                           (y, ctrl.logYCheck.isChecked())):
            if not np.isfinite(value) or (log and value <= 0):
                return None
            coords.append(float(np.log10(value)) if log else float(value))
        return tuple(coords)

    def _on_series_log_mode_changed(self, _checked=None):
        """
        Redraw and rescale the series points after the log mode changes.

        Parameters:
        _checked (bool or None): New check state (unused; both are read).
        """
        self._update_series_scatter()
        self._rescale_series()

    # ------------------------------------------------------------------
    # Optional y vs x fit
    # ------------------------------------------------------------------

    def _refresh_xy_fit(self):
        """
        Fit the current resonator's series plot data if it changed, and draw it.

        The saved fit is reused when its inputs match the plotted x and y
        exactly. The outputs (or the failure) are shown in the plot title.
        """
        if self._xy_fit is None:
            return
        di = self._data_idx
        x = self._get_x_array(di).copy()
        y = self._get_y_array(di).copy()
        popt, p0, error = self._fit_and_save_xy(di, x, y)
        self._show_xy_fit(x, popt, p0, error)

    def _show_xy_fit(self, x, popt, p0, error):
        """
        Draw the open resonator's xy fit, its parameters, and its guess.

        Parameters:
        x (np.ndarray): plotted x values (for the curve's range).
        popt (np.ndarray or None): fitted parameters, or None.
        p0 (np.ndarray or None): guess used, or None.
        error (str or None): error message if the fit raised.
        """
        xs, ys = self._xy_fit.curve(
            x, popt, log_x=self._plot_series.ctrl.logXCheck.isChecked())
        self._xy_fit_curve.setData([] if xs is None else xs,
                                   [] if ys is None else ys)
        if error is not None:
            detail = f'fit failed ({error})'
            self._apply_status_label.setText('xy fit failed')
        elif popt is None:
            detail = 'no fit'
        else:
            detail = self._xy_fit.describe(popt)
        self._plot_series.setTitle(f'Series  |  {self._xy_fit.name}: {detail}')
        if self._guess_edits:
            saved = self._xy_store.load(self._data_idx)
            user = saved is not None and saved.p0_user
            self._guess_status.setText(
                'xy fit guess (yours; Reset for automatic)' if user
                else 'xy fit guess (automatic)')
            for i, edit in enumerate(self._guess_edits):
                edit.blockSignals(True)
                edit.setText('' if p0 is None else f'{p0[i]:.6g}')
                edit.blockSignals(False)
            self._shown_guess = (None if p0 is None
                                 else np.asarray(p0, dtype=float))
        self._update_chosen_x()

    def _on_xy_guess_edited(self):
        """
        Refit the open resonator with the guess typed in the inputs.

        Does nothing if the guess didn't change; shows an error (and restores
        the shown guess) if an input isn't a number.
        """
        try:
            p0 = np.array([float(edit.text()) for edit in self._guess_edits])
        except ValueError:
            self._apply_status_label.setText(
                'xy fit guess: every input must be a number')
            self._refresh_xy_fit()
            return
        shown = getattr(self, '_shown_guess', None)
        if shown is not None and np.allclose(p0, shown, rtol=1e-6, atol=0):
            return
        self._refit_xy(p0=p0)

    def _reset_xy_guess(self):
        """
        Refit the open resonator with the fit's own guess.
        """
        self._refit_xy(reset_guess=True)

    def _refit_xy(self, p0=None, reset_guess=False):
        """
        Refit the open resonator with a given guess, or the fit's own, and
        show it.

        Parameters:
        p0 (np.ndarray or None): the user's guess, or None.
        reset_guess (bool): If True, drop a saved user guess and use the
            fit's own guess.
        """
        di = self._data_idx
        x = self._get_x_array(di).copy()
        y = self._get_y_array(di).copy()
        popt, used, error = self._fit_and_save_xy(di, x, y, p0=p0,
                                                  reset_guess=reset_guess)
        self._show_xy_fit(x, popt, used, error)

    def _fit_and_save_xy(self, data_idx: int, x, y, p0=None, reset_guess=False):
        """
        Fit one resonator's series data and save it, unless the saved fit used
        the same inputs (and no new guess is given).

        A guess the user entered for the resonator is saved and reused when
        it is refitted (e.g. after its data changed), until ``reset_guess``.
        Safe to call from the UI thread and the background worker.

        Parameters:
        data_idx (int): Resonator index.
        x (np.ndarray): x value of each series index (NaN if unavailable).
        y (np.ndarray): y value of each series index (NaN if unavailable).
        p0 (np.ndarray or None): a new guess from the user, which forces a
            refit; or None (default) to use the saved user guess, if any, or
            the fit's own guess.
        reset_guess (bool): If True, refit with the fit's own guess and
            forget a saved user guess. Default False.

        Returns:
        popt (np.ndarray or None): fitted parameters, or None if the fit
            failed or there were too few points.
        p0 (np.ndarray or None): guess used, or None.
        error (str or None): Error message if the fit raised, else None.
        """
        store = self._xy_store
        saved = store.load(data_idx)
        user = p0 is not None
        if not user and not reset_guess:
            if saved is not None and store.is_current(data_idx, x, y):
                return saved.popt, saved.p0, None
            if saved is not None and saved.p0_user and saved.p0 is not None:
                p0, user = saved.p0, True
        try:
            popt, used = self._xy_fit.run(x, y, p0=p0)
            error = None
        except Exception as exc:
            popt, used, error = None, None, f'{type(exc).__name__}: {exc}'
        if used is None and user:
            used = p0  # keep the user's guess even if the fit couldn't run
        store.save(data_idx, x, y, popt, used, p0_user=user)
        if self._y_target is not None:
            store.save_fit_chosen_x(self._fit_chosen_x(popt, x),
                                    data_idx=data_idx)
        return popt, used, error

    def _fit_xy_in_background(self, worker_ars, data_idx: int, x=None, y=None):
        """
        Fit and save one resonator's series data from the worker runners.

        Parameters:
        worker_ars (list of AnalysisRunner): One worker runner per series
            point.
        data_idx (int): Resonator index whose series points are all
            pre-fitted.
        x, y (np.ndarray or None): Plotted values per series point, if
            already computed. None (default) computes them from
            ``worker_ars``.
        """
        if self._xy_fit is None:
            return
        if x is None or y is None:
            x, y = self._compute_row_values(worker_ars, data_idx, store=False)
        try:
            _, _, error = self._fit_and_save_xy(data_idx, x, y)
            if error is not None:
                print(f'[init-all] xy fit for data_idx={data_idx} failed: '
                      f'{error}')
        except Exception as exc:
            print(f'[init-all] saving xy fit for data_idx={data_idx} failed: '
                  f'{type(exc).__name__}: {exc}')

    # ------------------------------------------------------------------
    # Optional chosen x (y_target)
    # ------------------------------------------------------------------

    def _x_to_plot(self, x):
        """
        Map an x value to the series plot's coordinate (see ``_plot_coords``).

        Parameters:
        x (float): Data value.

        Returns:
        coord (float or None): the plot coordinate, or None if it can't be
            drawn (NaN, or <= 0 on a log axis).
        """
        log = self._plot_series.ctrl.logXCheck.isChecked()
        if not np.isfinite(x) or (log and x <= 0):
            return None
        return float(np.log10(x)) if log else float(x)

    def _x_from_plot(self, coord):
        """
        Map a series plot x coordinate back to a data value.

        Parameters:
        coord (float): Plot coordinate.

        Returns:
        x (float): the data value (10 ** coord on a log axis).
        """
        log = self._plot_series.ctrl.logXCheck.isChecked()
        return float(10 ** coord) if log else float(coord)

    def _fit_chosen_x(self, popt, x):
        """
        Return the x at which a fit reaches the target y.

        Safe to call from the background worker.

        Parameters:
        popt (np.ndarray or None): fitted parameters of one resonator.
        x (np.ndarray): its x value per series index (for the range of the
            numerical inverse).

        Returns:
        x (float): the fit's x for the target, or NaN.
        """
        return self._xy_fit.x_at_y(popt, self._y_target, x=x,
                                   log_x=self._xscale == 'log')

    def _recompute_fit_chosen_x(self):
        """
        Recompute and save the fit's x for every resonator the user hasn't
        chosen an x for, from the saved fits.
        """
        fit_x, popt = self._xy_store.all_fits()
        values = np.array([self._fit_chosen_x(popt[di], fit_x[di])
                           for di in range(self._nrows)], dtype=float)
        self._xy_store.save_fit_chosen_x(values)

    def _update_chosen_x(self):
        """
        Show the open resonator's chosen x: the line, and the text below the
        plot saying where it came from.
        """
        if self._y_target is None:
            return
        x, user = self._xy_store.load_chosen_x(self._data_idx)
        line = self._chosen_x_line
        coord = self._x_to_plot(x)
        if coord is None:
            line.setVisible(False)
        else:
            line.setPen(self._chosen_x_pens[bool(user)])
            line.setValue(coord)
            line.setVisible(True)
            self._chosen_x_label.valueChanged()
        target = f'{self._y_name} = {self._y_target:.4g}'
        how = ('Shift+click the series plot, or drag the vertical line, to '
               f'choose the {self._x_name} yourself.')
        if user:
            text = f'{self._x_name} = {x:.4g}, chosen by you'
            tip = (f"Reset returns to the {self._x_name} at which the fit "
                   f"reaches {target}. {how}")
        elif np.isfinite(x):
            text = f'{self._x_name} = {x:.4g}, from the fit'
            tip = f'The {self._x_name} at which the fit reaches {target}. {how}'
        else:
            text = f'{self._x_name}: none from the fit'
            tip = f'There is no fit, or it does not reach {target}. {how}'
        self._chosen_status.setText(text)
        self._chosen_status.setToolTip(tip)
        self._chosen_reset_btn.setEnabled(bool(user))

    def _set_user_chosen_x(self, x):
        """
        Choose an x for the open resonator (instead of the fit's), save and
        show it.

        Parameters:
        x (float): the chosen x value.
        """
        self._xy_store.save_chosen_x(self._data_idx, x, user=True)
        self._update_chosen_x()

    def _reset_chosen_x(self):
        """
        Drop the user's choice for the open resonator and use the fit's x.
        """
        di = self._data_idx
        saved = self._xy_store.load(di)
        x = (np.nan if saved is None
             else self._fit_chosen_x(saved.popt, saved.fit_x))
        self._xy_store.save_chosen_x(di, x, user=False)
        self._update_chosen_x()

    def _on_chosen_x_dragged(self, line):
        """
        Choose the x the line was dragged to.

        Parameters:
        line (pg.InfiniteLine): the chosen-x line.
        """
        self._set_user_chosen_x(self._x_from_plot(line.value()))

    def _on_series_plot_clicked(self, ev):
        """
        Shift+click on the series plot: choose the x under the cursor.

        Parameters:
        ev (MouseClickEvent): the scene's click event.
        """
        if (ev.button() != _Qt.LeftButton
                or not (ev.modifiers() & _Qt.ShiftModifier)):
            return
        vb = self._plot_series.vb
        pos = ev.scenePos()
        if not vb.sceneBoundingRect().contains(pos):
            return
        self._set_user_chosen_x(self._x_from_plot(vb.mapSceneToView(pos).x()))
        ev.accept()

    def _on_y_target_edited(self):
        """
        Use the target typed below the plot: recompute the fit's x for every
        resonator (keeping the user's choices) and show the open one.
        """
        try:
            value = float(self._y_target_edit.text())
        except ValueError:
            self._apply_status_label.setText('target must be a number')
            self._y_target_edit.setText(f'{self._y_target:.6g}')
            return
        if value == self._y_target:
            return
        self._y_target = value
        self._xy_store.y_target = value
        if self._y_target_line is not None:
            self._y_target_line.setPos(value)
        self._recompute_fit_chosen_x()
        self._update_chosen_x()

    def _update_selected_marker(self):
        """Draw a white ring around the currently selected series point."""
        if self._series_idx is None:
            self._selected_marker.setData([], [])
            return
        x = self._get_x_array(self._data_idx)
        y = self._get_y_array(self._data_idx)
        coords = self._plot_coords(x[self._series_idx], y[self._series_idx])
        if coords is None:
            self._selected_marker.setData([], [])
        else:
            self._selected_marker.setData([coords[0]], [coords[1]])

    def _update_waterfall(self):
        """
        Reload and redraw the ``|S21|`` waterfall for the current data_idx.
        """
        for curve in self._waterfall_curves:
            self._plot_waterfall.removeItem(curve)
        self._waterfall_curves.clear()

        offset = 0.0
        for i, AR in enumerate(self._ARs):
            r, g, b = _series_color(i, self._n_series)
            pen = pg.mkPen(color=(r, g, b), width=1)
            try:
                ff = np.asarray(AR.DS.ff[self._data_idx])
                zf = np.asarray(AR.DS.zf[self._data_idx])
                dB = 20.0 * np.log10(np.abs(zf))
                dB += offset - dB.min()
                offset = dB.max()
                curve = self._plot_waterfall.plot(ff, dB, pen=pen)
                self._waterfall_curves.append(curve)
            except Exception:
                pass  # data not yet available for this series index / resonator


################################################################################
# Convenience entry point
################################################################################

def run_iq_series(
    make_custom_steps=None, cal_yaml_path='iq', analysis_yaml_path='iq',
    root=None, n_series=None, x_param_name='ares', x_name=None,
    y_param_name='a', start_idx=None, data_idxs=None,
    title="IQ Series", ui_scale=1.0, plot_scale=1.0, xy_fit=None, datasets=None,
    x_values=None, xscale='linear', yscale='linear', hold_series_point=False,
    mask_nearby_tones=False, y_target=None, y_range=None,
):
    """
    Build one AnalysisRunner per series index, then launch the IQSeriesWindow.

    Pass either ``make_custom_steps`` (with ``root`` and ``n_series``), to
    create one DataSet per series point, or ``datasets``, to use DataSets you
    already have.

    Parameters:
    make_custom_steps (callable or None): ``make_custom_steps(series_idx) ->
        list[plStep]``.  Called once per series index to produce the custom
        calibration steps that load data for that series point. Each point's
        DataSet is stored in ``root/series_{i:03d}``. None if ``datasets`` is
        given.
    cal_yaml_path (str): Path to the calibration YAML file, or one of the
        shorthand aliases ``'iq'``, ``'ts'``, ``'ts_offres'``. Only used with
        ``make_custom_steps``. Default 'iq'.
    analysis_yaml_path (str or None): Path to the analysis YAML file, or one
        of the shorthand aliases ``'iq'``, ``'ts'``, ``'ts_offres'``. Default
        'iq'. With ``datasets``, None uses the analysis definition already
        embedded in each DataSet.
    root (zarr.Group or None): Parent zarr group for the series points
        (with ``make_custom_steps``) and for the session state and xy fits.
        With ``datasets`` it is optional: None keeps the session state in
        memory only, so the next session can't resume.
    n_series (int or None): Number of series indices. Required with
        ``make_custom_steps``; with ``datasets``, defaults to (and must
        equal) ``len(datasets)``.
    x_param_name (str): Name of the pipeline parameter to use as x on the
        series scatter.  Loaded as ``AR.DS.<x_param_name>[data_idx]`` for each
        (series_idx, data_idx) pair so x can vary per resonator. Default
        ``'ares'``.
    x_name (str or None): Label for the x-axis of the series plot (e.g.
        ``'Power (dBm)'``). None (default) uses ``x_param_name``.
    y_param_name (str): Name of the fit parameter to plot on the series scatter.
        Must be one of ``['fr', 'Qr', 'amp', 'phi', 'a', 'Qc', 'Qi']``.
        ``Qc = Qr / amp`` and ``Qi = 1 / (1/Qr - 1/Qc)``. Default ``'a'``.
    start_idx (int or None): Position in ``data_idxs`` to start at (not a
        ``data_idx``), regardless of the saved state. None (default)
        resumes the last session at the data index open when it closed, or
        at an earlier entry of ``data_idxs`` never viewed (moved on from),
        so stepping forward never skips one. Rows pre-fitted in the
        background don't count as viewed. See ``resume_position``.
    data_idxs (list of int or None): Data indices to review and fit, in
        increasing order (they are sorted). Only these rows are visited and
        fitted in the background. None
        (default) uses every row.
    title (str): Window title. Default ``'IQ Series'``.
    ui_scale (float): Font and widget size multiplier. Default 1.0.
    plot_scale (float): Plot area height multiplier. Default 1.0.
    xy_fit (SeriesXYFit or None): Optional fit of the series plot's
        ``y_param_name`` vs x data, one per resonator. Each resonator is
        fitted once all its series points are pre-fitted in the background, and
        again whenever its plotted data changes. Fits are saved to
        ``xy_fit.group``, or ``root/xy_fit`` if that is None, as one ``popt``
        array of shape (nrows, M) (and ``p0``, the guesses, if the fit
        ``uses_guess``; the window then shows editable guess inputs). None
        (default) disables fitting.
    datasets (list of DataSet or None): One existing DataSet per series
        point, in order, all with the same number of rows. Their stored
        data is used and extended; the background worker opens its own
        copies (``DataSet.copy``). None if ``make_custom_steps`` is given.
    x_values (array-like or None): One fixed x value per series point (the
        same for every resonator), e.g. the drive power of each DataSet when
        it isn't stored in it. Used instead of ``x_param_name``; label it
        with ``x_name`` (default 'x'). None (default) loads x from the
        DataSets.
    xscale, yscale (str): Series-plot axis scales. Can be 'linear' (default)
        or 'log' (base 10; points with x or y <= 0 are not drawn).
    hold_series_point (bool): Initial state of the Hold Series Point
        toggle. If on, the selected series point stays selected when the
        data index changes (its panels show the new row). If off (default),
        changing the data index deselects it.
    mask_nearby_tones (bool): If True, a row's default IQ fit mask (when
        it has no saved mask, including in background pre-fits) cuts the
        sweep halfway to the nearest other tone on each side
        (``citkid.res.mask.nearby_tone_mask``, keeping at least 25% of the
        sweep). Other tones are the DataSet's ``fres``, without calibration
        tones (``res_idxs < 0``). Reset Mask returns to this default. If
        False (default), the default mask is the whole sweep.
    y_target (float or None): Target value of ``y_param_name``, e.g. the
        nonlinearity parameter a_nl to tune each resonator to. Needs
        ``xy_fit``. For each resonator, the x at which its fit reaches the
        target (e.g. the tone
        power, for ``a_vs_power_fit``) is marked by a dashed vertical line
        on the series plot, with its value shown below the plot. Shift+click
        on the plot, or drag the line, to choose a different x for that
        resonator (solid line); Reset returns to the fit's value. The target
        can be edited below the plot. The chosen x of every resonator is
        saved with the fits as ``x_chosen`` (nrows,; NaN where none), with
        ``x_chosen_user`` marking the ones you chose, e.g.
        ``root['xy_fit/x_chosen'][...]``. None (default) chooses nothing.
    y_range (tuple or None): (lo, hi) the series plot's y axis is
        held to, with a 5% margin, whatever the data (e.g. the
        fit range of a_nl). Default None: fit the data.

    Returns:
    win (IQSeriesWindow): The created (and already shown) window.

    Raises:
    ValueError: If ``y_param_name`` is not a supported fit parameter, the
        series inputs are inconsistent (see ``series_runners``), ``xscale``
        or ``yscale`` isn't 'linear' or 'log', or ``y_target`` is given
        without ``xy_fit``.
    TypeError: If ``datasets`` contains something other than DataSets.
    RuntimeError: If saved xy fits come from a different fit definition
        and the user cancels the overwrite popup.

    Notes:
    Session state (viewed and pre-fitted rows) is stored in
    ``root.attrs['series_state']``; delete that attribute to start over.
    Results are written to a fast unsharded buffer during the session and
    merged into the sharded arrays when the window closes. If Python
    crashes first, the data is still readable, and the next session merges
    it on close (or call ``DS.consolidate_storage()`` on each series point's
    DataSet).
    """
    _DIRECT = {'fr': 0, 'Qr': 1, 'amp': 2, 'phi': 3, 'a': 4}
    _VALID = list(_DIRECT) + ['Qc', 'Qi']
    if y_param_name not in _VALID:
        raise ValueError(
            f'y_param_name must be one of {_VALID}; got {y_param_name!r}.'
        )
    y_name = y_param_name

    def y_func(AR, data_idx):
        """
        Return ``y_param_name`` from one runner's IQ fit.

        Parameters:
        AR (AnalysisRunner): Runner for one series index.
        data_idx (int): Resonator index.

        Returns:
        val (float or None): The parameter, or None if it is unavailable or
            not finite.
        """
        try:
            popt = np.asarray(AR.DS.iq_popt[data_idx], dtype=float)
            if y_param_name in _DIRECT:
                val = popt[_DIRECT[y_param_name]]
            else:
                Qi, Qc, _, _ = qi_qc(popt[1], popt[2])
                val = Qc if y_param_name == 'Qc' else Qi
            return None if not np.isfinite(val) else float(val)
        except Exception:
            return None
    ARs = series_runners(make_custom_steps, datasets, cal_yaml_path,
                         analysis_yaml_path, root, n_series)
    if x_name is None:
        x_name = 'x' if x_values is not None else x_param_name

    app = get_qapp(title)

    win = IQSeriesWindow(
        ARs=ARs,
        x_param_name=x_param_name,
        x_name=x_name,
        x_values=x_values,
        y_func=y_func,
        y_name=y_name,
        start_idx=start_idx,
        data_idxs=data_idxs,
        title=title,
        ui_scale=ui_scale,
        plot_scale=plot_scale,
        state_group=root,
        xy_fit=xy_fit,
        background_fitting=True,
        xscale=xscale,
        yscale=yscale,
        hold_series_point=hold_series_point,
        mask_nearby_tones=mask_nearby_tones,
        y_target=y_target, y_range=y_range,
    )
    win.show()
    app.exec()
    return win


def series_runners(
    make_custom_steps=None, datasets=None, cal_yaml_path='iq',
    analysis_yaml_path='iq', root=None, n_series=None
):
    """
    Build one AnalysisRunner per series point, from loading steps or DataSets.

    Parameters:
    make_custom_steps (callable or None): Builds new DataSets in ``root``
        (see ``build_series_runners``). Exactly one of this and ``datasets``.
    datasets (list of DataSet or None): Existing DataSets, one per series
        point, all with the same number of rows. Their in-memory caches are
        cleared (``DataSet.clear_cache``), so only saved values count.
    cal_yaml_path (str): Calibration YAML path or alias, for
        ``make_custom_steps``.
    analysis_yaml_path (str or None): Analysis YAML path or alias. With
        ``datasets``, None uses each DataSet's embedded analysis definition.
    root (zarr.Group or None): Parent group; required with
        ``make_custom_steps``.
    n_series (int or None): Number of series points; required with
        ``make_custom_steps``, and must match ``len(datasets)`` if given with
        ``datasets``.

    Returns:
    ARs (list of AnalysisRunner): One runner per series point.

    Raises:
    ValueError: If neither or both of ``make_custom_steps`` and ``datasets``
        are given, ``root`` or ``n_series`` is missing, ``datasets`` is
        empty, ``n_series`` doesn't match, or the datasets have different
        numbers of rows.
    TypeError: If ``datasets`` contains something other than DataSets.
    """
    if (make_custom_steps is None) == (datasets is None):
        raise ValueError('Pass exactly one of make_custom_steps or datasets')
    if make_custom_steps is not None:
        if root is None or n_series is None:
            raise ValueError('make_custom_steps requires root and n_series')
        if analysis_yaml_path is None:
            raise ValueError('make_custom_steps requires analysis_yaml_path')
        return build_series_runners(make_custom_steps, cal_yaml_path,
                                    analysis_yaml_path, root, n_series)
    datasets = list(datasets)
    if not datasets:
        raise ValueError('datasets must contain at least one DataSet')
    bad = [type(ds).__name__ for ds in datasets if not isinstance(ds, DataSet)]
    if bad:
        raise TypeError(f'datasets must be DataSet objects; got {bad}')
    if n_series is not None and int(n_series) != len(datasets):
        raise ValueError(f'n_series ({n_series}) does not match '
                         f'len(datasets) ({len(datasets)})')
    # The window works from what is saved. Values cached in memory (e.g. from
    # an earlier session, or a store deleted and recreated since the
    # DataSets were opened) would otherwise count as done without being
    # saved.
    for ds in datasets:
        ds.clear_cache()
    nrows = [int(ds.nrows) for ds in datasets]
    if len(set(nrows)) != 1:
        raise ValueError(
            f'all datasets must have the same number of rows; got {nrows}')
    return [AnalysisRunner(ds, analysis_yaml_path=analysis_yaml_path)
            for ds in datasets]


def build_series_runners(
    make_custom_steps, cal_yaml_path, analysis_yaml_path, root, n_series
):
    """
    Build one buffered DataSet + AnalysisRunner per series index.

    Parameters:
    make_custom_steps (callable): ``make_custom_steps(series_idx) ->
        list[plStep]`` calibration steps that load one series point's data.
    cal_yaml_path (str): Calibration YAML path or alias.
    analysis_yaml_path (str): Analysis YAML path or alias.
    root (zarr.Group): Parent group; series ``i`` uses ``root/series_{i:03d}``.
    n_series (int): Number of series indices.

    Returns:
    ARs (list of AnalysisRunner): One runner per series index.
    """
    ARs = []
    for i in range(n_series):
        group = root.require_group(f'series_{i:03d}')
        DS = DataSet(
            zarr_path=group,
            cal_yaml_path=cal_yaml_path,
            custom_cal_steps=make_custom_steps(i),
            write_buffer=True,
        )
        ARs.append(AnalysisRunner(DS, analysis_yaml_path=analysis_yaml_path))
    return ARs
