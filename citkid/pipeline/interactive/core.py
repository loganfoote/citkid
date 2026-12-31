"""
Provide the stackable interactive analysis framework for pipeline steps.

Re-running a step deletes (rather than marks as NaN) any downstream outputs.

Core concepts:
- ``StepPanel``: one "card" in the stacked UI.
- ``register_panel``: decorator that binds panels to step names.
- ``InteractiveAnalysisWindow``: main window that stacks panels.
- ``run_interactive``: convenience entry point.
"""

import concurrent.futures
import traceback
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
import threading

from ..analysis import AnalysisRunner
from . import marks as _marks
from ...qt_compat import (
    responsive_busy,
    run_responsive,
    TITLE_BAR_MARGIN,
    Qt as _Qt,
    available_screen_geometry,
    delete_on_close,
    fit_window_to_screen,
    get_qapp,
    scroll_area_content_height,
    vbox_height_for_width,
    WIDGET_FONT_PT,
    TICK_FONT_PT,
    LABEL_FONT_PT,
    font_px,
    widget_font_stylesheet,
    hint_label,
    help_html,
    toggle_help_dialog,
    scale_plot_fonts,
)
from ...signal.iq import density_subsample as _density_subsample


################################################################################
# Panel registry
################################################################################

_PANEL_REGISTRY: dict[tuple, type] = {}


def register_panel(*step_names):
    """
    Make a class decorator that registers a StepPanel subclass for a group of
    step names.

    Parameters:
    *step_names (str): One or more pipeline step names this panel handles,
        in execution order.

    Returns:
    decorator (callable): class decorator that registers the class and
        returns it unchanged.

    Examples:
        @register_panel('fit_gain')
        class GainFitPanel(StepPanel):
            ...
    """
    def decorator(cls):
        """
        Register ``cls`` for ``step_names``.

        Parameters:
        cls (type): StepPanel subclass.

        Returns:
        cls (type): the same class.
        """
        _PANEL_REGISTRY[tuple(step_names)] = cls
        return cls
    return decorator


def get_panel_class(step_names):
    """
    Return the StepPanel subclass registered for step_names.

    Lookup order:
    1. Exact tuple match in the registry.
    2. Single-step fallback: (step_names[0],) in the registry.
    3. DefaultStepPanel (always available).

    Parameters:
    step_names (tuple of str): Step name tuple to look up.

    Returns:
    type: A StepPanel subclass.
    """
    if step_names in _PANEL_REGISTRY:
        return _PANEL_REGISTRY[step_names]
    if len(step_names) >= 1 and (step_names[0],) in _PANEL_REGISTRY:
        return _PANEL_REGISTRY[(step_names[0],)]
    return DefaultStepPanel


################################################################################
# Fonts
################################################################################


def compact_combo(combo, n_chars=14):
    """
    Make a combo box only as wide as ``n_chars`` characters.

    By default a combo box is as wide as its longest item, so long items
    (e.g. quantity names) can make a toolbar wider than the screen. The
    drop-down list still shows the full items.

    Parameters:
    combo (QComboBox): the combo box.
    n_chars (int): width in characters. Default 14.

    Returns:
    combo (QComboBox): the same combo box.
    """
    policy = QtWidgets.QComboBox.SizeAdjustPolicy
    combo.setSizeAdjustPolicy(policy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(int(n_chars))
    return combo


class StatusLabel(QtWidgets.QLabel):
    """
    A label for changing messages, whose width never follows its text.

    A plain QLabel's minimum width is its text's width, so a longer message
    widens the row it is in, which can push a splitter or the window and
    make the plots and panels shift. This label's minimum width is fixed
    (``min_width``), and it grows only into space the layout gives it; a
    message that doesn't fit is clipped on the right.

    Parameters:
    text (str): Initial text. Default ''.
    min_width (int): Minimum width in pixels. Default 0.
    parent (QWidget or None): Parent widget.
    """

    def __init__(self, text='', min_width=0, parent=None):
        """
        Set the text and fixed minimum width. See the class docstring for
        parameters.
        """
        super().__init__(text, parent)
        self._min_width = int(min_width)
        self.setMinimumWidth(self._min_width)

    def minimumSizeHint(self):
        """
        Return the fixed minimum width and the normal minimum height.
        """
        hint = super().minimumSizeHint()
        return QtCore.QSize(self._min_width, hint.height())


# Help dialog sections shared by the pipeline windows
PANEL_HELP = ('Panel buttons', [
    ('Run', 'Run the panel with its current settings, then every panel '
            'after it'),
    ('Save', "Save the panel's results (they are also saved when you move "
             'to another data index)'),
    ('Bad Data', "Mark the panel's results bad (NaN) for this data index"),
    ('Reset Mask', 'Reset the mask to the full frequency range (circle fit '
                   'and IQ fit panels); click Run to apply'),
    ('Settings', 'Step parameters; click Run to apply a change'),
    ('Panel header', 'Click to collapse or expand the panel'),
])
PLOT_HELP = ('Mouse', [
    ('Drag a shaded region', 'Move or resize a mask (circle fit, IQ fit '
                             'and x calibration panels); click Run to '
                             'apply'),
    ('Shift+drag', 'Select a new mask range on the amplitude plot (circle '
                   'fit, IQ fit and pole calibration panels)'),
    ('Dashed lines', 'Drag to set the theta band (fixed-theta x '
                     'calibration panel); click Run to apply'),
    ('Scroll / drag', 'Zoom / pan a plot'),
    ('Right-click', 'Plot menu (axes, log scale, export)'),
])


# Shrink-to-fit limits: plots keep at least this fraction of their height,
# and fonts at least this fraction of their size.
MIN_PLOT_FACTOR = 0.35
# Width of a panel's control column (left of its plots), logical pixels
SIDE_WIDTH = 150
MIN_FONT_FACTOR = 0.7


def apply_ui_scale(window, ui_scale):
    """
    Set the widget and plot font sizes of a window.

    Parameters:
    window (QMainWindow): window whose central widget holds the content.
    ui_scale (float): font size multiplier.
    """
    window.centralWidget().setStyleSheet(widget_font_stylesheet(ui_scale))
    for view in window.findChildren(pg.GraphicsLayoutWidget):
        plots = [item for item in view.ci.items
                 if isinstance(item, pg.PlotItem)]
        scale_plot_fonts(ui_scale, *plots)


def shrink_to_fit(window, content_height, plot_widgets, ui_scale, max_height,
                  max_width):
    """
    Shrink plot heights, then fonts, until a window's content fits a screen.

    Plots shrink first, down to ``MIN_PLOT_FACTOR`` of their minimum heights
    (as a smaller ``plot_scale`` would); if the content still doesn't fit
    (or the window is wider than the screen), fonts shrink in steps down to
    ``MIN_FONT_FACTOR`` of ``ui_scale``. A font step that doesn't make the
    window smaller (e.g. the width is set by plot minimum widths) is undone,
    and shrinking stops. Nothing changes if it already fits.

    Parameters:
    window (QMainWindow): the window, at its final width.
    content_height (callable): ``content_height()`` returns the height
        needed to show everything without scrolling, at the current width.
    plot_widgets (list of QWidget): plot widgets whose minimum heights may
        shrink.
    ui_scale (float): font size multiplier the window was built with.
    max_height (int): height available, in logical pixels.
    max_width (int): width available, in logical pixels.

    Returns:
    plot_factor (float): factor applied to the plot heights (1 if none).
    font_scale (float): font size multiplier now in use.
    """
    base = [(w, w.minimumHeight()) for w in plot_widgets
            if w.minimumHeight() > 0]
    base_total = sum(h for _, h in base)
    plot_factor, font_scale = 1.0, float(ui_scale)
    for _ in range(12):
        window.layout().activate()
        need_h = content_height()
        need_w = window.minimumSizeHint().width()
        if need_h <= max_height and need_w <= max_width:
            break
        if need_h > max_height and base_total and plot_factor > MIN_PLOT_FACTOR:
            plots_now = base_total * plot_factor
            wanted = (max_height - (need_h - plots_now)) / base_total
            new_factor = max(MIN_PLOT_FACTOR, min(plot_factor, wanted))
            if new_factor < plot_factor - 1e-3:
                plot_factor = new_factor
                for widget, height in base:
                    widget.setMinimumHeight(max(1, round(height * plot_factor)))
                continue
        if font_scale <= ui_scale * MIN_FONT_FACTOR + 1e-9:
            break  # as small as allowed; the panels scroll
        previous = font_scale
        font_scale = max(ui_scale * MIN_FONT_FACTOR, font_scale * 0.9)
        apply_ui_scale(window, font_scale)
        window.layout().activate()
        smaller_h = need_h > max_height and content_height() < need_h
        smaller_w = (need_w > max_width
                     and window.minimumSizeHint().width() < need_w)
        if not (smaller_h or smaller_w):
            font_scale = previous  # no help: undo and stop
            apply_ui_scale(window, font_scale)
            break
    return plot_factor, font_scale


################################################################################
# Base panel
################################################################################

class NanOutputsWrite:
    """
    The zarr side of marking one row of one DataSet bad.

    Built by ``StepPanel._store_nan_outputs`` after the bad values are in
    memory, so it can run later (e.g. in a background thread).

    Attributes:
    DS (DataSet): Dataset to write to.
    rows (np.ndarray): Rows affected.
    delete (list of str): Parameters whose saved rows are deleted.
    write (list of str): Parameters whose in-memory rows are written.
    """

    def __init__(self, DS, rows, delete, write):
        """
        Store the work. See the class docstring for parameters.
        """
        self.DS = DS
        self.rows = rows
        self.delete = list(delete)
        self.write = list(write)

    def run(self):
        """
        Delete, then write. One delete call, so the zarr store is listed once.
        """
        if self.delete:
            self.DS.delete_saved_params(self.delete, data_idx=self.rows)
        for name in self.write:
            self.DS._write_per_row_param(name, data_idx=self.rows)


class StepPanel(QtWidgets.QWidget):
    """
    Abstract base class for an interactive analysis step panel.

    Each panel owns one or more pipeline steps. Override setup_ui,
    get_params_for_step, and update_plots in subclasses.

    Signals:
    downstream_rerun (pyqtSignal(object)): Emitted (with self as payload) when
        trigger_downstream is called after a successful run.
        InteractiveAnalysisWindow connects to this to clear and mark all
        downstream panels as needing a re-run.

    Attributes:
    bad_scope (str): the scope of the tone mark a window records when
        this panel's Bad Data is pressed: 'global' (default; the tone
        leaves every later stage, since its outputs are NaN from here
        on) or 'local' (a panel whose outputs no later stage needs,
        e.g. the IQ fit: the tone stays good elsewhere).

    Parameters:
    AR (AnalysisRunner): The analysis runner whose execute_step will be
        called.
    step_names (tuple of str): Names of the steps this panel executes, in
        order.
    data_idx (int or None): Initial data index for per-row steps. None until
        set.
    ui_scale (float): Font and widget size multiplier. Default 1.0.
    plot_scale (float): Plot area height multiplier. Default 1.0.
    parent (QWidget or None): Parent widget.
    """

    #: Emitted when downstream panels should re-run.  Payload is *self*.
    downstream_rerun = QtCore.pyqtSignal(object)
    #: Emitted when the user marks this panel's row bad, so the window marks
    #: the later panels bad too.  Payload is *self*.
    marked_bad = QtCore.pyqtSignal(object)
    #: Scope of the tone mark the window records for Bad Data
    bad_scope = 'global'
    #: True: on moving to a row whose outputs exist (in memory or saved),
    #: show them instead of rerunning the steps, prefetched or not (a
    #: review of saved fits: no refit, nothing to save on leaving).
    #: False (default): rerun unless the row was prefetched
    show_saved_on_nav = False
    #: Emitted when the user clicks "Run +" to run this panel and all following.
    run_from_here = QtCore.pyqtSignal()

    def __init__(
        self, AR: AnalysisRunner, step_names: tuple, data_idx=None,
        ui_scale: float = 1.0, plot_scale: float = 1.0, parent=None,
    ):
        """
        Resolve the panel's steps and build its widgets. See the class
        docstring for parameters.

        Raises:
        ValueError: If a step name is not in ``AR.analysis_steps``.
        """
        super().__init__(parent)
        self.AR = AR
        self.step_names = tuple(step_names)
        self.data_idx = data_idx
        self.ui_scale = ui_scale
        self.plot_scale = plot_scale
        self.panel_index: int | None = None  # set by InteractiveAnalysisWindow
        self._has_run = False
        self._last_error: Exception | None = None
        # True after run_steps succeeds; cleared after save
        self._dirty: bool = False
        # True when an upstream panel invalidated this panel
        self._needs_run: bool = False
        # auto-scale plots on first update_plots per index
        self._autorange_next: bool = True

        # Resolve plStep objects from the runner
        available = {s.name: s for s in AR.analysis_steps}
        self.steps = []
        for name in step_names:
            if name not in available:
                raise ValueError(
                    f"Step '{name}' not found in AR.analysis_steps. "
                    f"Available: {sorted(available)}"
                )
            self.steps.append(available[name])

        self.setup_ui()

    # ------------------------------------------------------------------
    # Override in subclasses
    # ------------------------------------------------------------------

    def setup_ui(self):
        """
        Build the panel's widgets. Called once during __init__.

        The base implementation adds a single status label. Override to
        replace this with domain-specific controls and plots.
        """
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        self._status_label = QtWidgets.QLabel("Not run")
        layout.addWidget(self._status_label)

    def _side_column(self):
        """
        Make the panel's layout: a column of controls, ``SIDE_WIDTH``
        wide, left of the plots, which take the rest of the width and
        all of the height. The section header puts its toggle button
        at the top of the column.

        Returns:
        root (QHBoxLayout): the panel's layout; add the plot widget to
            it with ``stretch = 1`` after the controls.
        ctrl (QVBoxLayout): the column's layout; add the controls to
            it (``_side_row`` for a labelled box) and end with a
            stretch so they stay at the top.
        """
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 6)
        root.setSpacing(6)
        self.side = QtWidgets.QWidget()
        self.side.setFixedWidth(round(SIDE_WIDTH * self.ui_scale))
        ctrl = QtWidgets.QVBoxLayout(self.side)
        ctrl.setContentsMargins(0, 0, 0, 0)
        ctrl.setSpacing(4)
        root.addWidget(self.side)
        return root, ctrl

    def _plot_widget(self, min_height):
        """
        Make the panel's plot widget: at least ``min_height`` (times
        ``plot_scale``) tall, and otherwise as tall as the window gives
        the panel (its own size hint is ignored, so the panels share the
        window's height instead of each asking for its preferred size).

        Parameters:
        min_height (int): minimum height in logical pixels, at
            ``plot_scale`` 1.

        Returns:
        gw (pg.GraphicsLayoutWidget): the plot widget.
        """
        gw = pg.GraphicsLayoutWidget()
        gw.setMinimumHeight(round(min_height * self.plot_scale))
        gw.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                         QtWidgets.QSizePolicy.Policy.Ignored)
        return gw

    @staticmethod
    def _side_row(ctrl, label, widget):
        """
        Put a label and a box on one line of the control column.

        Parameters:
        ctrl (QVBoxLayout): the column's layout (``_side_column``).
        label (str): the label.
        widget (QWidget): the box; it takes the rest of the line.
        """
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(QtWidgets.QLabel(label))
        row.addWidget(widget, 1)
        ctrl.addLayout(row)

    def get_params_for_step(self, step):
        """
        Return user-controlled parameters for step as {name: value}.

        Called by run_steps just before each step executes. Override to
        return widget values (e.g. spinbox, combobox).

        Parameters:
        step (plStep): The step about to be executed.

        Returns:
        params (dict): Mapping of parameter name to value. Only
            user-controlled parameters need to be included; pipeline-produced
            parameters are resolved automatically.
        """
        return {}

    def update_plots(self):
        """
        Refresh all plots and displays after the steps have run successfully.

        Override in subclasses to read results from self.AR.DS and update
        plot widgets.
        """
        pass

    def clear_plots(self):
        """
        Blank all plot displays without re-running steps.

        Override in subclasses to set all plot curves to empty data, reset
        status labels, etc.  Called by the series windows when the user
        navigates to a different resonator so the panels do not show stale
        results.
        """
        pass

    def refresh_plots(self):
        """
        Call ``update_plots``, then blank curves that have no finite points.

        Data marked bad is NaN. An all-NaN curve has no bounds, so pyqtgraph
        autoscaling would warn ("All-NaN slice encountered"); an empty curve
        is simply skipped.
        """
        self.update_plots()
        self._blank_nonfinite_items()

    def blank_plots(self):
        """
        Call ``clear_plots``, then drop data pyqtgraph keeps for empty curves.
        """
        self.clear_plots()
        self._blank_nonfinite_items()

    def _blank_nonfinite_items(self):
        """
        Empty every plot data item in this panel with no finite (x, y) point.

        Notes:
        Given empty data, a pyqtgraph 0.13 ``PlotDataItem`` only hides its
        symbol scatter, which keeps the old points. Qt still asks that hidden
        scatter for its bounds, so old all-NaN points warn too. The scatter is
        therefore cleared as well.
        """
        views = (self.findChildren(pg.GraphicsLayoutWidget)
                 + self.findChildren(pg.PlotWidget))
        for view in views:
            plots = (view.ci.items
                     if isinstance(view, pg.GraphicsLayoutWidget)
                     else [view.getPlotItem()])
            for plot in plots:
                if not hasattr(plot, 'listDataItems'):
                    continue
                for item in plot.listDataItems():
                    x, y = item.getData()
                    if x is not None and len(x):
                        finite = (np.isfinite(np.asarray(x, dtype=float))
                                  & np.isfinite(np.asarray(y, dtype=float)))
                        if finite.any():
                            continue
                        item.setData([], [])
                    item.scatter.clear()

    def _scale_plot_fonts(self, *plot_items):
        """
        Apply self.ui_scale to tick labels, axis labels, and titles on each
        of the supplied pyqtgraph PlotItem objects.

        Call at the end of setup_ui after all plots have been created.

        Parameters:
        *plot_items (pg.PlotItem): Plots to style.
        """
        scale_plot_fonts(self.ui_scale, *plot_items)

    # ------------------------------------------------------------------
    # Core execution
    # ------------------------------------------------------------------

    def run_steps(self, save=False):
        """
        Execute each step owned by this panel, then call update_plots.

        Global and global-res steps always receive data_idx=None; per-row
        and vectorized steps receive self.data_idx.

        Parameters:
        save (bool): Passed directly to AnalysisRunner.execute_step.
            Default False.

        Returns:
        ok (bool): True if all steps succeeded, False if any step raised.

        Notes:
        The steps run in a worker thread (``run_responsive``) so the window
        keeps responding during long fits; widget values are read before and
        the plots updated after.
        """
        # Read the widgets here, on the GUI thread.
        plan = [
            (step,
             None if step.func_type in ("global", "global-res")
             else self.data_idx,
             self.get_params_for_step(step))
            for step in self.steps
        ]

        def execute():
            """
            Run the steps in order, stopping at the first error or failed row.

            Returns:
            step (plStep or None): step that failed, or None.
            exc (Exception or None): the exception it raised.
            failures (dict or None): its failed rows, ``{data_idx: traceback}``.
            """
            for step, step_di, params in plan:
                try:
                    self.AR.execute_step(
                        step, data_idx=step_di, user_params=params, save=save
                    )
                except Exception as exc:
                    return step, exc, None
                failures = getattr(self.AR, '_last_failures', None)
                if failures:
                    return step, None, dict(failures)
            return None, None, None

        step, exc, failures = run_responsive(execute)
        if exc is not None:
            self._last_error = exc
            self._on_step_error(step, exc)
            return False
        if failures:
            failed_idxs = sorted(failures.keys())
            err = RuntimeError(
                f"Step '{step.name}' failed for row(s): {failed_idxs}"
            )
            self._last_error = err
            msg = f"Error in '{step.name}': {err}"
            if hasattr(self, "_status_label"):
                self._status_label.setText(msg)
            for di, tb_str in sorted(failures.items()):
                print(f"--- Row {di} ---\n{tb_str}")
            return False

        self._has_run = True
        self._last_error = None
        self._dirty = True
        self._needs_run = False
        try:
            self.refresh_plots()
        except Exception as exc:
            print(f"Warning: update_plots() raised in {self.step_names}: {exc}")
        return True

    def run_current(self, save=False):
        """
        Run only this panel and mark downstream panels stale.

        Parameters:
        save (bool): Passed through to run_steps.

        Returns:
        bool: True when the panel ran successfully.
        """
        self.prepare_run()
        if hasattr(self, "_status_label"):
            self._status_label.setText("Running…")
            QtWidgets.QApplication.processEvents()
        ok = self.run_steps(save=save)
        if ok:
            if hasattr(self, "_status_label"):
                self._status_label.setText("Done ✓")
            self.trigger_downstream()
        return ok

    def prepare_run(self):
        """
        Called by _run_through_panel immediately before run_steps on each
        panel.

        Base implementation is a no-op. Sub-classes may override to perform
        pre-run setup (e.g. rebuilding a mask from the current region state).
        """

    def autoscale_plots(self):
        """
        Auto-range every plot widget owned by this panel.

        Base implementation is a no-op. Sub-classes should override this
        and call plot.autoRange() on each PlotItem. Called by the window
        when the user presses the rescale shortcut.
        """

    def trigger_downstream(self):
        """
        Emit downstream_rerun to ask the window to mark all following panels
        stale because their outputs were invalidated by this panel.

        Call this at the end of a user-triggered action (e.g. button click
        after run_steps succeeds.
        """
        self.downstream_rerun.emit(self)

    def save_outputs(self):
        """
        Persist the most recent in-memory outputs of every step owned by this
        panel to the zarr file. Does not re-run the steps. Raises if any step
        has no cached results yet.

        The widgets are read here; the zarr writes run in a worker thread
        (``run_responsive``), so the window keeps responding on slow drives.
        """
        AR = self.AR
        plan = [
            (step,
             None if step.func_type in ("global", "global-res")
             else self.data_idx,
             self.get_params_for_step(step))
            for step in self.steps
        ]

        def write():
            """
            Save the user parameters, then the outputs (no Qt calls).
            A step this runner never executed (e.g. a row marked bad while
            its saved fit was shown) has its in-memory outputs written
            directly: Bad Data has already deleted the saved ones.
            """
            executed = getattr(AR, '_step_state', None)
            for step, step_di, user_params in plan:
                if not user_params:
                    continue
                pipeline_scope, step_index = AR._resolve_step_scope(step)
                AR._add_user_params(
                    step,
                    user_params,
                    data_idx=step_di,
                    save=True,
                    pipeline_scope=pipeline_scope,
                    step_index=step_index,
                )
            for step, step_di, _ in plan:
                if isinstance(executed, dict) and step.name not in executed:
                    AR.DS.write_params(
                        list(step.return_names),
                        data_idx=(None if step_di is None
                                  else np.atleast_1d(step_di)))
                else:
                    AR.save_step_outputs(step, data_idx=step_di)

        run_responsive(write)
        self._dirty = False

    def _write_nan_outputs(self, redraw=True, save=False, keep=()):
        """
        Write placeholder "bad data" outputs for the current row only.

        Everything computed from these outputs for the row is invalidated
        too, as when the step is rerun: later analysis outputs and
        calibration products (e.g. ``xt`` and ``sxx_*`` from ``poly_x``), in
        memory and in zarr. Otherwise stale values (e.g. a series-plot point)
        would survive the bad mark.

        Sub-classes should override _nan_outputs to return the dict of
        {return_name: bad_value} appropriate for their step(s).

        Parameters:
        redraw (bool): If True (default), redraw the plots afterwards. The
            series windows pass False when marking several series points,
            and redraw once at the end.
        save (bool): If True, write the bad outputs to zarr now. If False
            (default), they are held in memory and the panel is marked dirty,
            to be saved with the panel's other outputs.
        keep (iterable of str): Downstream names not to delete from zarr,
            because the caller writes them next (e.g. the bad outputs of the
            later panels).

        Returns:
        ok (bool): True on success, False if no override is provided or an
            error occurs.
        """
        job = self._store_nan_outputs(save=save, keep=keep)
        if job is None:
            return False
        try:
            job.run()
        except Exception as exc:
            print(f"_write_nan_outputs failed in {self.step_names}: {exc}")
            return False
        if redraw:
            try:
                self.refresh_plots()
            except Exception:
                pass
        return True

    def _store_nan_outputs(self, save=False, keep=()):
        """
        Mark the current row bad in memory, and return the matching zarr work.

        The bad outputs are stored in memory, and everything computed from
        them for the row is invalidated in memory (see ``_write_nan_outputs``).
        Invalidated rows are never read back from zarr, so the returned job
        can run later, e.g. in a background thread.

        Parameters:
        save (bool): If True, the job writes the bad outputs to zarr and the
            panel is not marked dirty. If False (default), the job deletes the
            saved outputs and the panel is marked dirty, to save the bad
            outputs with the panel's other outputs.
        keep (iterable of str): Downstream names the job doesn't delete,
            because the caller writes them (e.g. the bad outputs of the later
            panels).

        Returns:
        job (NanOutputsWrite or None): The zarr deletes and writes, or None if
            no override of ``_nan_outputs`` is provided or an error occurs.
        """
        nan_vals = self._nan_outputs()
        if not nan_vals:
            return None
        try:
            DS = self.AR.DS
            di = int(self.data_idx)
            data_idx_arr = np.atleast_1d(np.asarray([di], dtype=np.int32))
            producers = {name: self._find_output_step(name)
                         for name in nan_vals}
            outputs = [name for name, step in producers.items()
                       if step is not None]
            downstream, delete = self._downstream_of(list(nan_vals),
                                                     data_idx_arr)
            DS.invalidate_memory_params(sorted(downstream) + outputs,
                                        data_idx=data_idx_arr)
            for name in outputs:
                producer, value = producers[name], nan_vals[name]
                pipeline_scope, step_index = self.AR._resolve_step_scope(
                    producer)
                DS._store_param(
                    name,
                    [value],
                    is_global=False,
                    data_idx=data_idx_arr,
                    pipeline_scope=pipeline_scope,
                    step_name=producer.name,
                    step_index=step_index,
                    save=False,
                )
            delete.difference_update(keep)
            self._has_run = True
            self._dirty = not save
            self._needs_run = False
            # Saved outputs are overwritten when saving, so they are only
            # deleted when the bad values stay in memory for now.
            return NanOutputsWrite(
                DS, data_idx_arr,
                delete=sorted(delete) + ([] if save else outputs),
                write=outputs if save else [],
            )
        except Exception as exc:
            print(f"_write_nan_outputs failed in {self.step_names}: {exc}")
            return None

    def _downstream_of(self, names, data_idx_arr):
        """
        Find everything computed from some outputs, for some rows.

        Uses the same invalidation plan as rerunning the producing steps:
        later analysis outputs and dependent calibration products.

        Parameters:
        names (list of str): Output names being replaced.
        data_idx_arr (np.ndarray): Rows affected.

        Returns:
        downstream (set of str): Names to drop from memory, excluding
            ``names``.
        delete (set of str): Names to delete from zarr, excluding ``names``.
        """
        downstream, delete = set(), set()
        producers = {}
        for name in names:
            step = self._find_output_step(name)
            if step is not None:
                producers[step.name] = step
        for step in producers.values():
            pipeline_scope, step_index = self.AR._resolve_step_scope(step)
            plan = self.AR._build_invalidation_plan(
                step, {}, data_idx_arr, pipeline_scope, step_index)
            downstream.update(plan["memory_invalidate"])
            delete.update(plan["zarr_delete"])
        downstream.difference_update(names)
        delete.difference_update(names)
        return downstream, delete

    def _nan_outputs(self):
        """
        Return a dict {return_name: bad_value} for each per-row output.

        Base implementation returns {} (no-op). Sub-classes should override
        this to provide placeholder values of the correct shape and dtype.

        Returns:
        dict: Mapping of output name to placeholder bad-data value.
        """
        return {}

    def mark_stale(self):
        """
        Mark this panel stale after an upstream rerun invalidated its outputs.
        """
        self._has_run = False
        self._dirty = False
        self._needs_run = True
        self._last_error = None
        self._autorange_next = True
        try:
            self.clear_plots()
        except Exception:
            pass
        if hasattr(self, "_status_label"):
            self._status_label.setText("Needs run")

    def prefetch_plot_data(self, di, AR=None):
        """
        Pre-compute numpy arrays needed by update_plots for di.

        Called from the background prefetch thread before the user navigates
        to di. Implementations must be thread-safe: only read from
        ``AR.DS``, only write to ``self._plot_cache``, and never touch a Qt
        object or a panel attribute the GUI thread changes.

        The base implementation is a no-op. Sub-classes with expensive numpy
        work inside update_plots (e.g. large array loads, np.polyval,
        subsampling) should override this method and store results in
        ``self._plot_cache[self._cache_key(AR, di)]``; update_plots then
        takes them with ``self._pop_plot_cache()``.

        Parameters:
        di (int): Data index to prefetch.
        AR (AnalysisRunner or None): Runner to read from. None (default)
            uses ``self.AR``. The series window passes the runner of the
            series point that will be shown, without changing ``self.AR``.
        """

    def _cache_key(self, AR, di):
        """
        Return the plot-cache key of a runner and row, so data prefetched
        for one series point is never shown for another.

        Parameters:
        AR (AnalysisRunner or None): Runner, or None for ``self.AR``.
        di (int): Data index.

        Returns:
        key (tuple): (id of the runner, data index).
        """
        return (id(self.AR if AR is None else AR), int(di))

    def _pop_plot_cache(self):
        """
        Remove and return the prefetched plot data of the current runner and
        row.

        Returns:
        cache (dict or None): Data stored by ``prefetch_plot_data``, or None
            if nothing was prefetched for them.
        """
        cache = getattr(self, '_plot_cache', None)
        if not cache:
            return None
        return cache.pop(self._cache_key(None, self.data_idx), None)

    def on_data_idx_changing(self):
        """
        Called by InteractiveAnalysisWindow just before run_steps when the
        active data index changes.

        Override in subclasses to reset panel-local state that is tied to a
        specific data index (e.g. an interactive mask region).
        """
        pass

    # ------------------------------------------------------------------
    # Parameter initialisation helpers
    # ------------------------------------------------------------------

    def _get_initial_user_param(
        self, step_name, param_name, data_idx, fallback=None
    ):
        """
        Return the best available initial value for a user-controlled
        parameter.

        Priority: (1) value stored in AR.DS from a previous run, (2) default
        from the analysis YAML, (3) fallback.

        Parameters:
        step_name (str): Name of the step that owns the parameter.
        param_name (str): Name of the parameter / DS attribute.
        data_idx (int or None): Data index currently active on this panel.
        fallback: Value to return when neither DS nor YAML provide a value.
            Default None.
        """
        # 1. Try DS attribute
        try:
            attr = getattr(self.AR.DS, param_name)
            val = attr[data_idx] if data_idx is not None else attr
            if val is not None:
                return val
        except Exception:
            pass
        # 2. Try YAML
        try:
            step = next(s for s in self.steps if s.name == step_name)
            yaml_params = self.AR._get_yaml_params(step)
            if (param_name in yaml_params
                    and yaml_params[param_name] is not None):
                return yaml_params[param_name]
        except Exception:
            pass
        return fallback

    def set_data_idx(self, data_idx):
        """Set a new data index and immediately re-run the panel."""
        self.data_idx = data_idx
        self.run_steps()

    def _find_output_step(self, output_name):
        """
        Return the step in this panel that produces output_name.
        """
        for step in self.steps:
            if output_name in step.return_names:
                return step
        return None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _outputs_exist(self):
        """
        Return True if every output produced by this panel's steps is already
        present (cached in memory or stored on disk) for the current data_idx.

        Only the last step's outputs are checked — earlier steps are
        prerequisites whose results are implicitly required for the final
        step to exist.

        Returns:
        exists (bool): True if all outputs are available.
        """
        DS = self.AR.DS
        check_steps = self.steps[-1:]  # last step's outputs are sufficient
        for step in check_steps:
            step_di = (
                None
                if step.func_type in ("global", "global-res")
                else self.data_idx
            )
            for name in step.return_names:
                try:
                    attr = getattr(DS, name)
                    val = attr[step_di]
                    if val is None:
                        return False
                except Exception:
                    return False
        return True

    def _auto_initialize(self):
        """
        Called once (via a zero-delay timer) after construction.

        If all output data already exist in the DataSet the plots are drawn
        immediately without re-running the step. Otherwise the steps are
        executed with default parameters (save=False) so that initial results
        are available for the first render.
        """
        self._ensure_global_prerequisites()
        if self._outputs_exist():
            self.refresh_plots()
        else:
            self.run_steps(save=False)

    def _ensure_global_prerequisites(self):
        """
        Silently run any global analysis steps in AR.path whose outputs are
        needed by this panel's steps but are not yet available in AR.DS,
        and save them.

        For example, ``make_fr_spans`` must run before ``fit_gain`` because
        ``fr_spans`` is a required input.  This method is called once during
        ``_auto_initialize`` so the dependency is satisfied automatically.
        The step runs through ``DS._execute_step``, without the runner's
        invalidation plan: a global prerequisite follows from its inputs,
        and when it is missing from the store while later outputs exist
        (an earlier session kept it in memory only), the rerun must keep
        them.
        """
        if not hasattr(self.AR, 'path'):
            return
        # Collect parameter names consumed by this panel's steps
        needed = set()
        for step in self.steps:
            needed.update(step.param_names)
        # Walk AR.path in order and run any global step whose outputs are both
        # needed and not yet available in DS.
        for step_dict in self.AR.path:
            step = step_dict['task']
            if step.func_type not in ('global', 'global-res'):
                continue
            if not needed.intersection(step.return_names):
                continue
            ds = self.AR.DS
            already_done = True
            for name in step.return_names:
                try:
                    val = getattr(ds, name)
                    if val is None:
                        already_done = False
                        break
                except Exception:
                    already_done = False
                    break
            if not already_done:
                scope, index = self.AR._resolve_step_scope(step)
                try:
                    run_responsive(ds._execute_step, step, data_idx=None,
                                   save=True, pipeline_scope=scope,
                                   step_index=index)
                except Exception as exc:
                    print(
                        f"Warning: auto-prerequisite '{step.name}' failed: "
                        f"{exc}"
                    )

    def _on_step_error(self, step, exc):
        """
        Handle a step-level execution error.

        Writes a short message to _status_label if it exists and prints the
        full traceback to stdout. Override to add custom error UI (e.g. a
        dialog).
        """
        msg = f"Error in '{step.name}': {exc}"
        if hasattr(self, "_status_label"):
            self._status_label.setText(msg)
        tb = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )
        print(tb)

    def _on_save_clicked(self):
        """
        Save the panel's outputs, after confirming if later panels are stale.
        """
        window = self.window()
        if hasattr(window, '_confirm_stale_downstream_before_save'):
            if not window._confirm_stale_downstream_before_save(self):
                return
        try:
            self.save_outputs()
            self._status_label.setText("Saved ✓")
        except Exception as exc:
            self._status_label.setText("Save error ✗")
            print(f"Save error: {exc}")

    def _on_run_clicked(self):
        """
        Run this panel only (Run button).
        """
        self.run_current()

    def _on_bad_data_clicked(self):
        """
        Mark the current row's outputs bad (NaN), and ask the window to mark
        the later panels bad too (``marked_bad``). A window that records
        tones in the store's tone marks sets ``before_bad``, a callable
        asked first; False from it cancels.
        """
        before = getattr(self, 'before_bad', None)
        if before is not None and before() is False:
            return
        self._status_label.setText("Marking bad…")
        QtWidgets.QApplication.processEvents()
        ok = self._write_nan_outputs()
        if ok:
            self._status_label.setText("Bad data marked ✓")
            self.marked_bad.emit(self)
        else:
            self._status_label.setText("Bad data failed ✗")

    def mark_bad_after(self, source_panel):
        """
        Mark this panel's current row bad because an earlier panel's row was
        marked bad: NaN outputs and blank plots, or stale if the panel has
        no bad outputs.

        Parameters:
        source_panel (StepPanel): The panel marked bad by the user.
        """
        if self._write_nan_outputs(redraw=False):
            self.blank_plots()
            if hasattr(self, "_status_label"):
                self._status_label.setText(
                    "Bad data marked (earlier panel) ✓")
        else:
            self.mark_stale()


################################################################################
# Default panel (fallback for unregistered steps)
################################################################################

class DefaultStepPanel(StepPanel):
    """
    Generic fallback panel for steps that have no registered custom panel.

    Displays the step names, a *Run* button, and a status indicator.
    On success it calls ``trigger_downstream`` to cascade re-runs.
    """

    def setup_ui(self):
        """
        Build the step-name label, Run and Save buttons, and status.
        """
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)

        names_str = " + ".join(self.step_names)
        layout.addWidget(QtWidgets.QLabel(f"<i>{names_str}</i>"))
        layout.addStretch()

        self._run_btn = QtWidgets.QPushButton("Run")
        self._run_btn.setToolTip(
            "Run this panel and the panels after it")
        self._run_btn.clicked.connect(
            lambda: self.run_from_here.emit())
        layout.addWidget(self._run_btn)

        self._save_btn = QtWidgets.QPushButton("Save")
        self._save_btn.clicked.connect(self._on_save_clicked)
        layout.addWidget(self._save_btn)

        self._status_label = QtWidgets.QLabel("—")
        self._status_label.setMinimumWidth(130)
        layout.addWidget(self._status_label)

    def _on_save_clicked(self):
        """
        Save the panel's outputs (same as the base class).
        """
        super()._on_save_clicked()

    def _on_step_error(self, step, exc: Exception):
        """
        Show a step error in the status label and print its traceback.

        Parameters:
        step (plStep): The step that failed.
        exc (Exception): The exception it raised.
        """
        msg = f"Error in '{step.name}': {exc}"
        if hasattr(self, "_status_label"):
            self._status_label.setText(msg)
        tb = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )
        print(tb)


################################################################################
# Collapsible section header
################################################################################

def _layout_widgets(layout):
    """
    List the widgets of a layout, nested layouts included.

    Parameters:
    layout (QLayout): the layout.

    Returns:
    widgets (list of QWidget): the widgets, in layout order.
    """
    out = []
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item.widget() is not None:
            out.append(item.widget())
        elif item.layout() is not None:
            out.extend(_layout_widgets(item.layout()))
    return out


class _SectionHeader(QtWidgets.QWidget):
    """
    Wraps a ``StepPanel`` with a collapsible toggle button.

    A panel with a control column (``StepPanel._side_column``) gets the
    button, and a label with the step names, at the top of the column;
    clicking the button hides or shows the panel's plots and controls.
    Otherwise the button is above the panel, with the step names joined
    by ``'→'``, and hides or shows the panel.

    Parameters:
    panel (StepPanel): Panel to wrap.
    parent (QWidget or None): Parent widget.
    """

    def __init__(self, panel: StepPanel, parent=None):
        """
        Build the toggle button and add the panel below it. See the class
        docstring for parameters.
        """
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(0)

        header_px = font_px(11, panel.ui_scale)
        self._btn = QtWidgets.QPushButton(self._label_text("▼", panel))
        self._btn.setCheckable(True)
        self._btn.setChecked(True)
        self._btn.setFlat(True)
        # Long step names would otherwise set the panels' minimum width (and
        # push the window off a small screen): clip the text, full text in
        # the tooltip.
        self._btn.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                QtWidgets.QSizePolicy.Policy.Fixed)
        self._btn.setToolTip("  →  ".join(panel.step_names))
        self._btn.setStyleSheet(
            "QPushButton {"
            "  text-align: left;"
            "  font-weight: bold;"
            f"  font-size: {header_px}px;"
            "  padding: 4px 8px;"
            "  border-bottom: 1px solid palette(mid);"
            "}"
        )
        self._btn.clicked.connect(self._on_toggle)
        self._panel = panel
        side = getattr(panel, 'side', None)
        if side is None:
            layout.addWidget(self._btn)
            self._collapsible = [panel]
        else:
            # Everything in the column but the button and the names
            # hides with the plots
            self._collapsible = _layout_widgets(side.layout())
            self._collapsible += [w for w in panel.children()
                                  if isinstance(w, pg.GraphicsLayoutWidget)]
            self._btn.setText(self._label_text('▼', panel))
            self._names = QtWidgets.QLabel('\n'.join(panel.step_names))
            self._names.setWordWrap(True)
            self._names.setStyleSheet(
                f'font-weight: bold; font-size: {header_px}px;')
            side.layout().insertWidget(0, self._names)
            side.layout().insertWidget(0, self._btn)
        layout.addWidget(panel)

    @staticmethod
    def _label_text(arrow: str, panel: StepPanel) -> str:
        """
        Build the header button text.

        Parameters:
        arrow (str): Expand/collapse arrow ('▼' or '▶').
        panel (StepPanel): The wrapped panel.

        Returns:
        text (str): Arrow, panel number, step names, and shortcut hint.
        """
        idx = panel.panel_index
        num_str = f"{idx + 1}: " if idx is not None else ""
        if getattr(panel, 'side', None) is not None:
            # In the control column: the number and the key hint only
            # (the names are on the label below)
            return (f'{arrow}  Panel {idx + 1}    [{idx + 1}]'
                    if idx is not None else f'{arrow}  Panel')
        names_str = "  →  ".join(panel.step_names)
        if idx is not None:
            n = idx + 1
            hints = f"[{n}] run+following"
            return f"{arrow}  {num_str}{names_str}    —    {hints}"
        return f"{arrow}  {num_str}{names_str}"

    def _on_toggle(self, checked: bool):
        """
        Show or hide the panel and update the arrow.

        Parameters:
        checked (bool): True to show the panel.
        """
        for w in self._collapsible:
            w.setVisible(checked)
        # A collapsed section gives its share of the height to the
        # others
        parent = self.parentWidget()
        if parent is not None and parent.layout() is not None:
            parent.layout().setStretchFactor(self, 1 if checked else 0)
        arrow = "▼" if checked else "▶"
        self._btn.setText(self._label_text(arrow, self._panel))


################################################################################
# Main window
################################################################################

class InteractiveAnalysisWindow(QtWidgets.QMainWindow):
    """
    Main window that vertically stacks step panels and orchestrates cascade
    re-runs.

    When panel i emits StepPanel.downstream_rerun, panels i+1, i+2, ... are
    re-run in sequence (stopping on the first failure).

    Parameters:
    AR (AnalysisRunner): Runner with loaded steps.
    panels (list of tuple of str): One tuple per panel group. Each tuple
        contains the step names that belong to that panel.
    start_idx (int): Index into data_idxs to start at. Default 0.
    data_idxs (list of int or None): Ordered sequence of data indices to
        navigate. None uses all rows.
    title (str): Window title.
    ui_scale (float): Font and widget size multiplier. Default 1.0.
    plot_scale (float): Plot area height multiplier. Default 1.0.
    parent (QWidget or None): Parent widget.
    """

    #: Emitted from the prefetch worker thread to update the status label.
    _prefetch_status_changed = QtCore.pyqtSignal(str)
    #: Emitted from the background save thread to update the save status label.
    _save_status_changed = QtCore.pyqtSignal(str)

    def __init__(
        self, AR: AnalysisRunner, panels: list, start_idx: int = 0,
        data_idxs=None, title: str = "Interactive Analysis",
        ui_scale: float = 1.0, plot_scale: float = 1.0, parent=None,
    ):
        """
        Build the toolbar, panels, and shortcuts, and schedule the first run.
        See the class docstring for parameters.
        """
        super().__init__(parent)
        delete_on_close(self)  # destroy on the GUI thread when closed
        self.AR = AR
        self._ui_scale = ui_scale
        self._plot_scale = plot_scale
        self.setWindowTitle(title)

        # Prefetch state — background thread pre-runs the next data index
        self._prefetch_thread: threading.Thread | None = None
        # index currently being prefetched
        self._prefetching_idx: int | None = None
        # index whose prefetch completed
        self._prefetched_idx: int | None = None
        self._prefetch_status_changed.connect(self._on_prefetch_status)

        # Background save state — single-worker thread pool serialises zarr
        # writes
        self._save_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="citkid-save"
        )
        self._save_count_lock = threading.Lock()
        self._saves_in_flight: int = 0
        self._save_status_changed.connect(self._on_save_status)

        # Navigation index list
        if data_idxs is None:
            try:
                n = int(AR.DS.nrows)
            except Exception:
                n = 1
            data_idxs = list(range(n))
        self._data_idxs: list = list(data_idxs)
        # Resolve starting position: start_idx is an index *into* data_idxs
        self._nav_pos: int = (
            max(0, min(int(start_idx), len(self._data_idxs) - 1))
            if self._data_idxs else 0)
        start_di = self._data_idxs[self._nav_pos] if self._data_idxs else 0
        # Row shown in the panels. It can be outside data_idxs if typed into
        # the spinbox; _nav_pos is then the nearest entry of data_idxs.
        self._current_di: int = start_di

        # Central widget + outer layout
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)

        # Toolbar: data_idx selector + navigation
        outer.addWidget(self._build_toolbar(start_di))

        # Scrollable panel area
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        self._container = QtWidgets.QWidget()
        self._panel_layout = QtWidgets.QVBoxLayout(self._container)
        # The panels share the height (their plots grow with the window)
        self._panel_layout.setSpacing(6)
        scroll.setWidget(self._container)
        outer.addWidget(scroll)
        self._scroll = scroll

        # Apply font scaling via stylesheet
        central.setStyleSheet(widget_font_stylesheet(ui_scale))

        # Build panels
        self.panels: list[StepPanel] = []
        for i, step_names_tuple in enumerate(panels):
            cls = get_panel_class(step_names_tuple)
            panel = cls(AR, step_names_tuple, data_idx=start_di,
                        ui_scale=ui_scale, plot_scale=plot_scale, parent=self)
            panel.panel_index = i
            panel.downstream_rerun.connect(self._on_panel_rerun)
            panel.marked_bad.connect(self._on_panel_marked_bad)
            panel.before_bad = (lambda p=panel: self._ask_bad_reason(p))
            self._add_panel(panel)
        self._bad_reason = None
        self._update_marks_label()

        # Keyboard shortcuts: navigate resonator index
        # Forward:  D key  or  Right arrow
        # Backward: A key  or  Left arrow
        for seq in ("D", "Right"):
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.activated.connect(lambda: self._advance(+1))
        for seq in ("A", "Left"):
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.activated.connect(lambda: self._advance(-1))

        # R: auto-scale all plot axes
        _sc_r = QtGui.QShortcut(QtGui.QKeySequence("R"), self)
        _sc_r.activated.connect(self._autoscale_all)

        # H: show or hide the help dialog
        QtGui.QShortcut(QtGui.QKeySequence("H"), self,
                        activated=self._toggle_help)
        # B (or M): mark the tone bad; N (or T): add a note (the store's
        # tone marks)
        for key in ('B', 'M'):
            QtGui.QShortcut(QtGui.QKeySequence(key), self,
                            activated=self._mark_tone_bad)
        for key in ('N', 'T'):
            QtGui.QShortcut(QtGui.QKeySequence(key), self,
                            activated=self._add_note)

        # Number keys 1-9: run panel N and all following (1-indexed).
        for idx in range(1, 10):
            seq = str(idx)
            _sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            _sc.activated.connect(lambda _i=idx-1: self._run_through_panel(_i))

        self._fit_to_screen(round(1200 * ui_scale))
        # Initialise panels in order once the event loop is running so that
        # the window is fully laid out and panels are initialised sequentially
        # (guaranteeing upstream data is ready before downstream panels run).
        QtCore.QTimer.singleShot(0, self._auto_initialize_all)
    # ------------------------------------------------------------------
    # Build helpers
    # ------------------------------------------------------------------

    def _fit_to_screen(self, width: int):
        """
        Size the window to the screen's height (the panels share it) and
        center it.

        The width is set first, since word-wrapped toolbar text makes the
        needed height depend on it. If the panels are taller than the screen,
        the plots shrink, then the fonts (``shrink_to_fit``); only past those
        limits do the panels scroll.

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
        geom = available_screen_geometry()
        plots = [w for panel in self.panels
                 for w in panel.findChildren(pg.GraphicsLayoutWidget)]
        shrink_to_fit(self, self._content_height, plots, self._ui_scale,
                      geom.height() - TITLE_BAR_MARGIN, geom.width())
        # The full screen height, so the plots are as tall as they can
        # be (the panels share the height); never shorter than needed
        fit_window_to_screen(
            self, frac=0.9,
            size=(self.width(), max(self._content_height(), geom.height())),
            height_margin=TITLE_BAR_MARGIN)

    def _scroll_width(self) -> int:
        """
        Return the width the panel scroll area gets at the current window
        width.

        Returns:
        width (int): Window width minus the central layout's margins, in
            logical pixels.
        """
        margins = self.centralWidget().layout().contentsMargins()
        return self.width() - margins.left() - margins.right()

    def _content_height(self) -> int:
        """
        Return the window height that shows every panel without scrolling,
        at the window's current width.

        Returns:
        height (int): Height of the toolbar (wrapped at the current width)
            plus the full height of the panels, in logical pixels.
        """
        return vbox_height_for_width(
            self.centralWidget().layout(), self.width(),
            {self._scroll: scroll_area_content_height(
                self._scroll, width=self._scroll_width())},
        )

    def _build_toolbar(self, data_idx) -> QtWidgets.QWidget:
        """
        Build the top toolbar: navigation, a ``data_idx`` spinbox and status
        labels, with the shortcut hints on a row of their own below.

        Parameters:
        data_idx (int or None): initial data index.

        Returns:
        w (QWidget): the toolbar.
        """
        w = QtWidgets.QWidget()
        rows = QtWidgets.QVBoxLayout(w)
        rows.setContentsMargins(4, 2, 4, 2)
        rows.setSpacing(2)
        layout = QtWidgets.QHBoxLayout()
        rows.addLayout(layout)

        # Previous button
        self._prev_btn = QtWidgets.QPushButton("\u25c0")
        self._prev_btn.setFixedWidth(30)
        self._prev_btn.setToolTip(
            "Previous index \u2014 saves all panels then steps back  "
            "(A or \u2190)"
        )
        self._prev_btn.clicked.connect(lambda: self._advance(-1))
        layout.addWidget(self._prev_btn)

        # Position indicator  "3 / 128"
        self._nav_label = QtWidgets.QLabel()
        self._nav_label.setMinimumWidth(60)
        self._nav_label.setAlignment(_Qt.AlignCenter)
        self._update_nav_label()
        layout.addWidget(self._nav_label)

        # Next button
        self._next_btn = QtWidgets.QPushButton("\u25b6")
        self._next_btn.setFixedWidth(30)
        self._next_btn.setToolTip(
            "Next index \u2014 saves all panels then steps forward  "
            "(D or \u2192)"
        )
        self._next_btn.clicked.connect(lambda: self._advance(+1))
        layout.addWidget(self._next_btn)

        layout.addSpacing(12)
        layout.addWidget(QtWidgets.QLabel("data_idx:"))

        self._idx_spin = QtWidgets.QSpinBox()
        # A typed row applies on Enter or when the box loses focus, so
        # typing '12' does not first run row 1
        self._idx_spin.setKeyboardTracking(False)
        self._idx_spin.setMinimum(0)
        try:
            max_idx = max(int(self.AR.DS.nrows) - 1, 0)
        except Exception:
            max_idx = 9999
        self._idx_spin.setMaximum(max_idx)
        if data_idx is not None:
            self._idx_spin.setValue(int(data_idx))
        self._idx_spin.valueChanged.connect(self._on_data_idx_changed)
        layout.addWidget(self._idx_spin)

        layout.addStretch(1)

        # Status messages must not widen the toolbar (and so the window)
        # when their text changes.
        self._prefetch_label = StatusLabel(min_width=110)
        self._prefetch_label.setToolTip(
            "Background prefetch status for the next data index"
        )
        layout.addWidget(self._prefetch_label)

        self._save_label = StatusLabel(min_width=90)
        self._save_label.setToolTip("Background save status")
        layout.addWidget(self._save_label)

        # The store's tone marks: mark the tone bad (every panel's outputs
        # NaN, with a reason) or add a note
        self._tone_bad_btn = QtWidgets.QPushButton("Mark tone bad")
        self._tone_bad_btn.setToolTip(
            "Mark this tone bad with a reason: every panel's outputs for "
            "it are NaN, and the store's tone marks record it (M)")
        self._tone_bad_btn.clicked.connect(self._mark_tone_bad)
        layout.addWidget(self._tone_bad_btn)
        self._note_btn = QtWidgets.QPushButton("Add note")
        self._note_btn.setToolTip(
            "Record a note on this tone in the store's tone marks; the "
            "tone is kept (T)")
        self._note_btn.clicked.connect(self._add_note)
        layout.addWidget(self._note_btn)
        self._marks_label = StatusLabel(min_width=120)
        self._marks_label.setToolTip("This tone's marks and notes in the "
                                     "store's tone marks")
        layout.addWidget(self._marks_label)

        self._hints_label = hint_label(
            "[\u2190/A  \u2192/D] navigate    [R] rescale    "
            "[N] run+following    [\u21e7N] run panel only    "
            "[M] mark tone bad    [T] add note    [H] help"
        )
        rows.addWidget(self._hints_label)
        return w

    def _update_nav_label(self):
        """
        Show the position in ``data_idxs``, or that the shown row (typed
        into the spinbox) is not in it.
        """
        n = len(self._data_idxs)
        current = getattr(self, '_current_di', None)
        if n and current is not None and current not in self._data_idxs:
            self._nav_label.setText(f"not in list ({n})")
        else:
            self._nav_label.setText(f"{self._nav_pos + 1} / {n}")

    def _submit_save(self, steps, AR, di, panel_names):
        """
        Submit a save task for ``di`` to the single-worker background thread.

        Parameters:
        steps (list of plStep): Steps whose outputs are saved.
        AR (AnalysisRunner): Runner that saves them.
        di (int): Data index of the outputs.
        panel_names (tuple of str): Step names of the panel, for messages.
        """
        with self._save_count_lock:
            self._saves_in_flight += 1
            count = self._saves_in_flight
        self._save_status_changed.emit(f"saving… ({count})")

        def _do_save():
            """
            Save each step's outputs and update the in-flight count.
            """
            try:
                for step in steps:
                    step_di = (
                        None
                        if step.func_type in ("global", "global-res")
                        else di
                    )
                    AR.save_step_outputs(step, data_idx=step_di)
            except Exception as exc:
                print(
                    f"Warning: background save failed for {panel_names}: {exc}"
                )
            finally:
                with self._save_count_lock:
                    self._saves_in_flight -= 1
                    remaining = self._saves_in_flight
                self._save_status_changed.emit(
                    "" if remaining == 0 else f"saving… ({remaining})"
                )

        self._save_executor.submit(_do_save)

    def _advance(self, delta: int):
        """Save dirty panels synchronously, then navigate.

        Saves are done on the main thread *before* the data index changes so
        that the in-memory cache still contains the old index's results.
        A background save would race against ``_on_data_idx_changed`` which
        overwrites the memory cache for the new index.
        """
        if not self._confirm_stale_downstream_before_leave():
            return
        for panel in self.panels:
            if not panel._dirty:
                continue
            panel._dirty = False
            try:
                panel.save_outputs()
            except Exception as exc:
                print(
                    f"Warning: save failed for {panel.step_names}: {exc}"
                )

        if (self._data_idxs
                and self._current_di != self._data_idxs[self._nav_pos]):
            # Showing a typed row outside data_idxs: return to the nearest
            # entry of data_idxs first
            new_pos = self._nav_pos
        else:
            new_pos = max(0, min(len(self._data_idxs) - 1,
                                 self._nav_pos + delta))
            if new_pos == self._nav_pos:
                return  # already at boundary
        self._nav_pos = new_pos
        new_di = self._data_idxs[new_pos]

        # Update spinbox without double-firing _on_data_idx_changed
        self._idx_spin.blockSignals(True)
        self._idx_spin.setValue(new_di)
        self._idx_spin.blockSignals(False)

        self._update_nav_label()
        self._on_data_idx_changed(new_di)

    def _add_panel(self, panel: StepPanel):
        """Add *panel* to the scroll area, separated by a horizontal line."""
        if self.panels:
            sep = QtWidgets.QFrame()
            sep.setFrameShape(QtWidgets.QFrame.Shape.HLine)
            sep.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
            self._panel_layout.addWidget(sep)
        header = _SectionHeader(panel)
        self._panel_layout.addWidget(header, stretch = 1)
        self.panels.append(panel)
        panel.run_from_here.connect(
            lambda p=panel: self._run_through_panel(p.panel_index)
        )

    # ------------------------------------------------------------------
    # Panel run helpers
    # ------------------------------------------------------------------

    def _run_panel_by_index(self, index: int):
        """Run only the panel at position *index* (0-based)."""
        if index >= len(self.panels):
            return
        panel = self.panels[index]
        panel.run_current()

    def _help_sections(self):
        """
        Return the help dialog's contents (see ``toggle_help_dialog``).

        Returns:
        sections (list): ``(heading, [(keys, description), ...])`` pairs.
        """
        return [
            ('Keyboard', [
                ('A / D  or  Left / Right', 'Previous / next data index'),
                ('R', 'Rescale every plot'),
                ('1-9', 'Run panel N and every panel after it'),
                ('B (or M)', "Mark the tone bad with a reason (every panel's "
                      "outputs NaN; recorded in the store's tone marks)"),
                ('N (or T)', "Add a note on the tone to the store's tone marks "
                      '(the tone is kept)'),
                ('H', 'Show / hide this help'),
            ]),
            PANEL_HELP,
            PLOT_HELP,
        ]

    def _toggle_help(self):
        """Show or hide the help dialog (H key)."""
        toggle_help_dialog(self, self.windowTitle(), self._help_sections())

    def _autoscale_all(self):
        """Auto-range every plot in every panel."""
        for panel in self.panels:
            panel.autoscale_plots()

    def _run_through_panel(self, index: int):
        """
        Run panel ``index`` and all panels that follow it, stopping on the
        first failure.

        Parameters:
        index (int): 0-based panel position.
        """
        if index >= len(self.panels):
            return
        for panel in self.panels[index:]:
            panel.prepare_run()
            if hasattr(panel, '_status_label'):
                panel._status_label.setText("Running\u2026")
                QtWidgets.QApplication.processEvents()
            try:
                ok = panel.run_steps()
            except Exception as exc:
                print(f"_run_through_panel: unexpected error in "
                      f"{panel.step_names}: {exc}")
                ok = False
            if ok:
                if hasattr(panel, '_status_label'):
                    panel._status_label.setText("Done \u2713")
            else:
                break

    # ------------------------------------------------------------------
    # Cascade logic
    # ------------------------------------------------------------------

    def _on_panel_rerun(self, source_panel: StepPanel):
        """
        Mark every panel that comes after ``source_panel`` as needing a rerun.

        Parameters:
        source_panel (StepPanel): Panel that was rerun.
        """
        try:
            src_idx = self.panels.index(source_panel)
        except ValueError:
            return
        for panel in self.panels[src_idx + 1:]:
            panel.mark_stale()

    def _on_panel_marked_bad(self, source_panel: StepPanel):
        """
        Mark every panel after ``source_panel`` bad for the current row.

        Parameters:
        source_panel (StepPanel): Panel the user marked bad.
        """
        try:
            src_idx = self.panels.index(source_panel)
        except ValueError:
            return
        for panel in self.panels[src_idx + 1:]:
            panel.mark_bad_after(source_panel)
        # The store's tone marks: the reason asked by _ask_bad_reason
        reason = getattr(self, '_bad_reason', None)
        self._bad_reason = None
        record = getattr(self, '_record', None)
        if reason is not None and record is not None:
            # The outputs are NaN from here on, so the mark is global,
            # unless no later stage needs this panel's outputs
            record('bad', reason, getattr(source_panel, 'bad_scope',
                                          'global'))
        update = getattr(self, '_update_marks_label', None)
        if update is not None:
            update()

    ############################################################################
    # The store's tone marks
    ############################################################################
    def _ask_bad_reason(self, panel = None):
        """
        Ask why the tone is bad before a panel marks it (``before_bad``);
        the reason is recorded when the panel reports the mark.

        Parameters:
        panel (StepPanel or None): the panel, for the mark's scope
            (``bad_scope``). Default None: global.

        Returns:
        go (bool): False if cancelled.
        """
        scope = getattr(panel, 'bad_scope', 'global')
        reason, _ = _marks.reason_and_scope(self._ask_reason(scope),
                                            scope)
        if reason is None:
            return False
        self._bad_reason = reason
        return True

    def _ask_reason(self, scope = 'global'):
        """
        Ask why the current tone is bad (``marks.ask_reason``); the scope
        is shown as a box that cannot be changed: global where the
        outputs become NaN, local for a panel no later stage needs.

        Parameters:
        scope (str): 'global' (default) or 'local'.

        Returns:
        choice (tuple or None): (reason, scope), or None if cancelled.
        """
        return _marks.ask_reason(self, f'Mark res {self._res_idx()} bad',
                                 scope = scope, forced = True)

    def _mark_tone_bad(self):
        """
        Mark the current tone bad with a reason: the first panel's Bad
        Data (every panel's outputs for this row become NaN), recorded
        in the store's tone marks (the button, or M).
        """
        if self.panels:
            self.panels[0]._on_bad_data_clicked()

    def _add_note(self):
        """
        Record a note on the current tone in the store's tone marks (the
        button, or T). The tone is kept.
        """
        note = self._ask_note()
        if note:
            self._record('note', note)
            self._update_marks_label()

    def _ask_note(self):
        """
        Ask for a note on the current tone (``marks.ask_note``).

        Returns:
        note (str or None): the note, or None if cancelled.
        """
        return _marks.ask_note(self, f'Note on res {self._res_idx()}')

    def _res_idx(self):
        """
        Return the current row's resonator index.

        Returns:
        res_idx (int or None): the index, or None if the DataSet has
            none.
        """
        try:
            return int(np.asarray(self.AR.DS.res_idxs[:])[self._current_di])
        except Exception:
            return None

    def _record(self, kind, text, scope = None):
        """
        Write a mark on the current tone to the store's tone marks
        (``marks.record``), if the DataSet is in a store.

        Parameters:
        kind (str): 'bad', 'note' or 'clear'.
        text (str): the reason or note.
        scope (str or None): 'global' or 'local'. Default None: the
            stage's default.

        Returns:
        written (bool): True if an entry was written.
        """
        root, stage, tuning = self._registry()
        return _marks.record(root, self._res_idx(), kind, text, stage,
                             scope, tuning)

    def _registry(self):
        """
        Return the store root, stage and tuning of the tone marks
        (``marks.registry``, ``daq_layout.mark_tuning``), kept for the
        DataSet's group: opening the root and finding the tuning read the
        store, which is slow on a network drive.

        Returns:
        root (zarr.Group or None): the store root, or None.
        stage (str): the DataSet's group path ('' without a registry).
        tuning (str or None): the stage's tuning.
        """
        from ... import daq_layout as dl
        grp = self._ds_root()
        cache = getattr(self, '_registry_cache', None)
        if cache is not None and cache[0] is grp:
            return cache[1]
        root, stage = _marks.registry(grp)
        tuning = None if root is None else dl.mark_tuning(root, stage)
        self._registry_cache = (grp, (root, stage, tuning))
        return root, stage, tuning

    def _ds_root(self):
        """
        Return the DataSet's zarr group, if any.

        Returns:
        grp (zarr.Group or None): ``AR.DS.root``, or None.
        """
        AR = getattr(self, 'AR', None)
        return getattr(getattr(AR, 'DS', None), 'root', None)

    def _update_marks_label(self):
        """
        Show the current tone's marks and notes from the store.
        """
        label = getattr(self, '_marks_label', None)
        if label is None:
            return
        root, stage, tuning = self._registry()
        r = self._res_idx()
        label.setText('' if root is None or r is None
                      else _marks.mark_label(root, r, stage, tuning))

    def _auto_initialize_all(self):
        """Initialise every panel in order so upstream data is always ready."""
        for panel in self.panels:
            panel._auto_initialize()
        # Start prefetching the next index while the user examines this one.
        QtCore.QTimer.singleShot(200, self._prefetch_next)

    def _on_data_idx_changed(self, value: int):
        """
        Propagate a new ``data_idx`` to all panels, then re-run every panel
        that contains at least one per-row or vectorized step (stopping on
        the first failure).

        If the next index was fully pre-computed by the background prefetch
        thread, panels skip ``run_steps`` and go straight to ``update_plots``.
        """
        current_di = self._current_di
        if (value != current_di
                and not self._confirm_stale_downstream_before_leave()):
            self._idx_spin.blockSignals(True)
            self._idx_spin.setValue(current_di)
            self._idx_spin.blockSignals(False)
            return

        if value != current_di:
            for panel in self.panels:
                if not panel._dirty:
                    continue
                panel._dirty = False
                try:
                    panel.save_outputs()
                except Exception as exc:
                    print(f"Warning: save failed for {panel.step_names}: {exc}")

        # Sync nav position when spinbox is changed manually. A row outside
        # data_idxs keeps the nearest entry as the nav position.
        self._current_di = value
        self._update_marks_label()
        if value in self._data_idxs:
            self._nav_pos = self._data_idxs.index(value)
        elif self._data_idxs:
            self._nav_pos = int(np.argmin(
                np.abs(np.asarray(self._data_idxs) - value)))
        self._update_nav_label()
        for panel in self.panels:
            panel.data_idx = value

        # If the prefetch thread is currently running for this index, wait
        # for it to finish while keeping the UI responsive.
        if (self._prefetch_thread is not None
                and self._prefetch_thread.is_alive()
                and self._prefetching_idx == value):
            while self._prefetch_thread.is_alive():
                self._prefetch_thread.join(timeout=0.05)
                QtWidgets.QApplication.processEvents()

        is_prefetched = (self._prefetched_idx == value)

        for panel in self.panels:
            has_per_row = any(
                s.func_type in ("per-row", "vectorized") for s in panel.steps
            )
            if has_per_row:
                panel.on_data_idx_changing()
                if ((is_prefetched or panel.show_saved_on_nav)
                        and panel._outputs_exist()):
                    # Results are already in the DS cache — just render them.
                    # Do not mark dirty here: prefetch is read-only and should
                    # not create new unsaved pipeline outputs.
                    panel._has_run = True
                    panel.refresh_plots()
                else:
                    ok = panel.run_steps()
                    if not ok:
                        break

        # Kick off prefetch of the next index in the navigation sequence.
        QtCore.QTimer.singleShot(200, self._prefetch_next)

    # ------------------------------------------------------------------
    # Prefetch
    # ------------------------------------------------------------------

    def _prefetch_next(self):
        """
        Start a background daemon thread that pre-computes panel plot caches
        for the next data index in the navigation sequence.

        Prefetch intentionally avoids executing pipeline steps because that
        mutates DS run history and can interfere with explicit save-on-nav
        semantics in interactive sessions.
        """
        next_pos = self._nav_pos + 1
        if next_pos >= len(self._data_idxs):
            return
        next_di = self._data_idxs[next_pos]

        # Nothing to do if already done or in progress for this index.
        if next_di == self._prefetched_idx:
            return
        if (self._prefetch_thread is not None
                and self._prefetch_thread.is_alive()
                and self._prefetching_idx == next_di):
            return

        # Only prefetch when a pipeline path is available.
        if not (hasattr(self.AR, 'path') and self.AR.path):
            return

        self._prefetching_idx = next_di
        self._prefetch_status_changed.emit(f"⟳ prefetch {next_di}")

        def _worker():
            """
            Prefetch every panel's plot data for ``next_di``.
            """
            try:
                # Pre-compute numpy plot data for each panel so update_plots
                # only has to call setData() when the user navigates here.
                for panel in self.panels:
                    try:
                        panel.prefetch_plot_data(next_di)
                    except Exception as exc:
                        print(f"[prefetch] prefetch_plot_data failed for "
                              f"{panel.step_names}: {exc}")
                self._prefetched_idx = next_di
                self._prefetch_status_changed.emit(f"✓ prefetch {next_di}")
            except Exception as exc:
                self._prefetch_status_changed.emit("")
                print(f"[prefetch] data_idx={next_di} failed: {exc}")

        self._prefetch_thread = threading.Thread(
            target=_worker, daemon=True, name=f"prefetch-{next_di}"
        )
        self._prefetch_thread.start()

    def _on_prefetch_status(self, msg: str):
        """
        Update the prefetch status label (always called on the UI thread via
        signal).

        Parameters:
        msg (str): Status text.
        """
        self._prefetch_label.setText(msg)
        # Auto-clear the "done" message after 4 seconds.
        if msg.startswith("✓"):
            # A bound slot (not a lambda) ties the timer to the label, so it
            # is cancelled if the window is deleted first.
            QtCore.QTimer.singleShot(4000, self._prefetch_label.clear)

    def _on_save_status(self, msg: str):
        """
        Update the save status label (always called on the UI thread via
        signal).

        Parameters:
        msg (str): Status text.
        """
        self._save_label.setText(msg)

    def closeEvent(self, event):
        """
        Submit any remaining dirty panels, then flush all background saves.

        Parameters:
        event (QCloseEvent): The close event (ignored while work is running
            or if the user cancels).
        """
        if responsive_busy():
            event.ignore()  # work in progress; close when it has finished
            return
        if not self._confirm_stale_downstream_before_leave():
            event.ignore()
            return
        for panel in self.panels:
            if not panel._dirty:
                continue
            panel._dirty = False
            self._submit_save(
                list(panel.steps), panel.AR, panel.data_idx, panel.step_names
            )

        with self._save_count_lock:
            pending = self._saves_in_flight
        if pending > 0:
            orig_title = self.windowTitle()
            self.setWindowTitle(f"{orig_title} — flushing saves…")
            QtWidgets.QApplication.processEvents()
        # Wait in a worker thread so the window keeps responding.
        run_responsive(self._save_executor.shutdown, wait=True)
        self._save_executor = None
        # The window (and its panels) is deleted right after it closes, so
        # let a running prefetch finish first.
        prefetch = getattr(self, '_prefetch_thread', None)
        while prefetch is not None and prefetch.is_alive():
            prefetch.join(timeout=0.05)
            QtWidgets.QApplication.processEvents()
        super().closeEvent(event)

    def _stale_panels_after(self, source_panel=None):
        """
        Return panels whose outputs were invalidated and have not been rerun.
        """
        start_index = 0
        if source_panel is not None:
            try:
                start_index = self.panels.index(source_panel) + 1
            except ValueError:
                start_index = 0
        return [panel for panel in self.panels[start_index:]
                if panel._needs_run]

    def _confirm_stale_downstream_before_save(self, source_panel):
        """
        Ask before saving when later panels remain stale.
        """
        stale = self._stale_panels_after(source_panel)
        if not stale:
            return True
        names = ", ".join(" + ".join(panel.step_names) for panel in stale)
        reply = QtWidgets.QMessageBox.question(
            self,
            "Downstream Panels Need Run",
            "Saving now will keep later panel outputs missing for this data "
            "index.\n\n"
            f"Panels needing a rerun: {names}\n\nContinue saving?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        return reply == QtWidgets.QMessageBox.StandardButton.Yes

    def _confirm_stale_downstream_before_leave(self):
        """
        Ask before leaving a data index or closing while panels remain stale.
        """
        stale = self._stale_panels_after()
        if not stale:
            return True
        names = ", ".join(" + ".join(panel.step_names) for panel in stale)
        reply = QtWidgets.QMessageBox.question(
            self,
            "Panels Need Run",
            "Earlier panel changes invalidated later panel outputs for this "
            "data index.\n\n"
            f"Panels needing a rerun: {names}\n\nLeave anyway?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        return reply == QtWidgets.QMessageBox.StandardButton.Yes


################################################################################
# Public entry point
################################################################################

def run_interactive(
    AR, panels=None, start_idx=0, data_idxs=None, title="Interactive Analysis",
    ui_scale=1.0, plot_scale=1.0, window_cls=None,
):
    """
    Build and show an InteractiveAnalysisWindow, then start the Qt event loop.

    Parameters:
    AR (AnalysisRunner): Runner with loaded steps. Must have AR.DS accessible
        for data_idx spinbox bounds.
    panels (list or None): Grouping of steps into panels. Each element is
        either a str (single step) or a list/tuple of strings (multi-step
        panel). If None, one panel per step is created from AR.path (when
        loaded from a YAML), or from AR.analysis_steps as a fallback.
    start_idx (int): Index into data_idxs to start at. Default 0.
    data_idxs (list of int or None): Ordered sequence of data indices to step
        through with the navigation buttons. None uses all rows.
    title (str): Window title. Default 'Interactive Analysis'.
    ui_scale (float): Scales text and widget chrome. 1.0 is the default size.
        Increase (e.g. 1.2) when text is too small; decrease (e.g. 0.85)
        when the interface is too large.
    plot_scale (float): Scales the minimum height of every plot area
        independently of text. 1.0 is the default.
    window_cls (type or None): A subclass of InteractiveAnalysisWindow to
        build. None (default): InteractiveAnalysisWindow.

    Returns:
    win (InteractiveAnalysisWindow): The window, returned after it is closed
        (the Qt event loop blocks until then).
    """
    app = get_qapp(title)

    # Default: one panel per step, derived from AR.path when available
    if panels is None:
        if hasattr(AR, "path") and AR.path:
            panels = [(sd["task"].name,) for sd in AR.path]
        else:
            panels = [(s.name,) for s in AR.analysis_steps]

    # Normalise: str → (str,), list → tuple
    normalized = []
    for p in panels:
        if isinstance(p, str):
            normalized.append((p,))
        else:
            normalized.append(tuple(p))

    cls = InteractiveAnalysisWindow if window_cls is None else window_cls
    win = cls(
        AR, normalized, start_idx=start_idx, data_idxs=data_idxs, title=title,
        ui_scale=ui_scale, plot_scale=plot_scale,
    )
    win.show()
    app.exec()
    return win
