"""
Tests for citkid.qt_compat.

The Qt constant resolution must work regardless of how pyqtgraph wraps its
binding.  We use lightweight stub classes (not MagicMock) to precisely control
which attribute names exist, avoiding MagicMock's auto-attribute generation.
"""

import pytest
from unittest.mock import patch


# ---------------------------------------------------------------------------
# Stub helpers
# ---------------------------------------------------------------------------

def _flat_qtcore():
    """QtCore where all constants live directly on Qt (PyQt5-style)."""
    class _Qt:
        ShiftModifier = 0x02000000
        LeftButton    = 0x00000001
        DotLine       = 3
        Horizontal    = 1

    class _QtCore:
        Qt = _Qt

    return _QtCore


def _nested_qtcore():
    """
    QtCore where constants are only inside nested enum classes (PyQt6-style).
    """
    class _KeyboardModifier:
        ShiftModifier = 0x02000000

    class _MouseButton:
        LeftButton = 0x00000001

    class _PenStyle:
        DotLine = 3

    class _Orientation:
        Horizontal = 1

    class _Qt:
        # No flat-namespace constants
        KeyboardModifier = _KeyboardModifier
        MouseButton      = _MouseButton
        PenStyle         = _PenStyle
        Orientation      = _Orientation

    class _QtCore:
        Qt = _Qt

    return _QtCore


def _empty_qtcore():
    """QtCore where Qt has no relevant constants at all."""
    class _Qt:
        pass

    class _QtCore:
        Qt = _Qt

    return _QtCore


# ---------------------------------------------------------------------------
# Tests: flat namespace (PyQt5-style)
# ---------------------------------------------------------------------------

# Constants available directly on QtCore.Qt.


def test_qt_flat_keyboard_modifier():
    with patch('citkid.qt_compat._QtCore', _flat_qtcore()):
        from citkid import qt_compat
        Qt = qt_compat._QtCompat()
        assert Qt.ShiftModifier == 0x02000000


def test_qt_flat_mouse_button():
    with patch('citkid.qt_compat._QtCore', _flat_qtcore()):
        from citkid import qt_compat
        Qt = qt_compat._QtCompat()
        assert Qt.LeftButton == 0x00000001


def test_qt_flat_pen_style():
    with patch('citkid.qt_compat._QtCore', _flat_qtcore()):
        from citkid import qt_compat
        Qt = qt_compat._QtCompat()
        assert Qt.DotLine == 3


def test_qt_flat_orientation():
    with patch('citkid.qt_compat._QtCore', _flat_qtcore()):
        from citkid import qt_compat
        Qt = qt_compat._QtCompat()
        assert Qt.Horizontal == 1


# ---------------------------------------------------------------------------
# Tests: nested enum namespace (PyQt6 / PySide6-style)
# ---------------------------------------------------------------------------

# Constants only in nested enum groups.


def test_qt_nested_keyboard_modifier_nested():
    with patch('citkid.qt_compat._QtCore', _nested_qtcore()):
        from citkid import qt_compat
        Qt = qt_compat._QtCompat()
        assert Qt.ShiftModifier == 0x02000000


def test_qt_nested_mouse_button_nested():
    with patch('citkid.qt_compat._QtCore', _nested_qtcore()):
        from citkid import qt_compat
        Qt = qt_compat._QtCompat()
        assert Qt.LeftButton == 0x00000001


def test_qt_nested_pen_style_nested():
    with patch('citkid.qt_compat._QtCore', _nested_qtcore()):
        from citkid import qt_compat
        Qt = qt_compat._QtCompat()
        assert Qt.DotLine == 3


def test_qt_nested_orientation_nested():
    with patch('citkid.qt_compat._QtCore', _nested_qtcore()):
        from citkid import qt_compat
        Qt = qt_compat._QtCompat()
        assert Qt.Horizontal == 1


# ---------------------------------------------------------------------------
# Tests: missing / error cases
# ---------------------------------------------------------------------------

# AttributeError raised for names that don't exist anywhere.


def test_qt_missing_unknown_name_raises():
    with patch('citkid.qt_compat._QtCore', _empty_qtcore()):
        from citkid import qt_compat
        Qt = qt_compat._QtCompat()
        with pytest.raises(AttributeError,
                           match="Qt has no member 'NonExistentConstant'"):
            _ = Qt.NonExistentConstant


def test_qt_missing_repr():
    with patch('citkid.qt_compat._QtCore', _flat_qtcore()):
        from citkid import qt_compat
        Qt = qt_compat._QtCompat()
        assert repr(Qt) == "<citkid.qt_compat.Qt>"



# ---------------------------------------------------------------------------
# Tests: application and window sizing helpers
# ---------------------------------------------------------------------------

class _StubScreen:
    """Screen stub with a fixed logical DPI and device pixel ratio."""

    def __init__(self, dpi, dpr):
        self._dpi, self._dpr = dpi, dpr

    def logicalDotsPerInch(self):
        return self._dpi

    def devicePixelRatio(self):
        return self._dpr


class _StubApp:
    """Application stub exposing a list of stub screens."""

    def __init__(self, *screens):
        self._screens = list(screens)

    def screens(self):
        return self._screens


@pytest.fixture
def qapp():
    """Return a QApplication (offscreen, from tests/conftest.py)."""
    from pyqtgraph.Qt import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.mark.parametrize('screens, expected', [
    ([_StubScreen(96, 1.0)], []),                          # 100% display
    ([_StubScreen(96, 2.5)], []),                          # scaled by Qt
    ([_StubScreen(240, 1.0)], [240]),                      # 250%, unscaled
    ([_StubScreen(96, 1.0), _StubScreen(144, 1.0)], [144]),
])
def test_unscaled_hidpi_screens(screens, expected):
    from citkid import qt_compat
    assert qt_compat._unscaled_hidpi_screens(_StubApp(*screens)) == expected


def test_get_qapp_creates_app_with_mkqapp():
    from citkid import qt_compat
    sentinel = object()
    with patch.object(qt_compat._QtWidgets.QApplication, 'instance',
                      return_value=None), \
         patch.object(qt_compat._pg, 'mkQApp', return_value=sentinel) as mk, \
         patch.object(qt_compat, '_use_system_ui_font') as use_font, \
         patch.object(qt_compat, 'set_app_icon') as set_icon:
        assert qt_compat.get_qapp('My GUI') is sentinel
    mk.assert_called_once_with('My GUI')
    use_font.assert_called_once_with(sentinel)
    set_icon.assert_called_once_with(sentinel)


def test_app_icon_from_file_or_drawn(qapp, tmp_path):
    """
    Every window gets the icon: the shipped icon.png, or the built-in
    drawing when the file is missing; the application's icon is set.
    """
    import os
    from citkid import qt_compat
    assert os.path.exists(qt_compat.ICON_PATH)
    icon = qt_compat.app_icon()
    assert not icon.isNull() and icon.pixmap(64).width() == 64
    with patch.object(qt_compat, 'ICON_PATH', str(tmp_path / 'none.png')):
        drawn = qt_compat.app_icon()
    assert not drawn.isNull() and drawn.pixmap(32).width() == 32
    pix = qt_compat.draw_icon(48)
    assert pix.width() == 48 and not pix.isNull()
    qt_compat.set_app_icon(qapp)
    assert not qapp.windowIcon().isNull()
    win = qt_compat._QtWidgets.QMainWindow()
    assert not win.windowIcon().isNull()
    win.deleteLater()


def test_delete_on_close_destroys_window_only_when_closed(qapp):
    """A closed window is destroyed by Qt; a cancelled close keeps it."""
    from pyqtgraph.Qt import QtCore, QtWidgets
    from citkid import qt_compat

    class _Refusing(QtWidgets.QMainWindow):
        def closeEvent(self, event):
            event.ignore()

    def flush_deletes():
        QtCore.QCoreApplication.sendPostedEvents(
            None, QtCore.QEvent.Type.DeferredDelete
        )

    win = QtWidgets.QMainWindow()
    win.result = [1, 2, 3]
    qt_compat.delete_on_close(win)
    win.show()
    win.close()
    flush_deletes()
    assert win.result == [1, 2, 3]          # plain attributes stay usable
    with pytest.raises(RuntimeError):
        win.isVisible()                     # the Qt object is gone

    refusing = _Refusing()
    qt_compat.delete_on_close(refusing)
    refusing.show()
    refusing.close()
    flush_deletes()
    assert refusing.isVisible()             # close was cancelled: not deleted
    refusing.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, False)
    refusing.hide()


def test_hold_pan_key_taps_then_scrolls_until_release(qapp):
    """A tap pans one step; holding scrolls at ``rate``; release stops it."""
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
    from citkid import qt_compat

    win = QtWidgets.QWidget()
    pans = []
    key = qt_compat.HoldPanKey('X', win, 0.2, pans.append, rate=0.5)

    key._on_press()
    assert pans == [0.2]
    key._on_press()                      # repeated press while held: ignored
    assert pans == [0.2]

    key._start_scroll()
    QtCore.QThread.msleep(50)
    key._scroll()
    assert len(pans) == 2
    assert 0 < pans[1] < 0.5 * 0.5       # rate * elapsed (well under 0.5 s)

    release = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyRelease,
                              QtCore.Qt.Key.Key_X,
                              QtCore.Qt.KeyboardModifier.NoModifier)
    other = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyRelease,
                            QtCore.Qt.Key.Key_Z,
                            QtCore.Qt.KeyboardModifier.NoModifier)
    assert key.eventFilter(win, other) is False
    assert key._held                     # other key: still scrolling
    assert key.eventFilter(win, release) is False
    assert not key._held
    assert not key._scroll_timer.isActive()

    key._on_press()                      # a new tap works after release
    assert pans[-1] == 0.2
    key.stop()


def test_use_system_ui_font_sets_app_font(qapp):
    """A known system UI font replaces the app default font."""
    from citkid import qt_compat
    original = qapp.font()
    try:
        with patch.object(qt_compat, '_windows_message_font',
                          return_value=('Arial', 9.0)):
            qt_compat._use_system_ui_font(qapp)
        assert qapp.font().family() == 'Arial'
        assert qapp.font().pointSizeF() == 9.0

        with patch.object(qt_compat, '_windows_message_font',
                          return_value=(None, None)):
            qt_compat._use_system_ui_font(qapp)
        assert qapp.font().family() == 'Arial'   # unknown: left unchanged
    finally:
        qapp.setFont(original)


def test_windows_message_font_is_plausible():
    """On Windows the message font is a real family at a normal UI size."""
    import sys
    from citkid import qt_compat
    family, point_size = qt_compat._windows_message_font()
    if sys.platform != 'win32':
        assert (family, point_size) == (None, None)
        return
    assert family
    assert 6 <= point_size <= 16


@pytest.mark.parametrize('screen, warns', [
    (_StubScreen(240, 1.0), True),
    (_StubScreen(96, 2.5), False),
])
def test_get_qapp_warns_on_existing_unscaled_app(screen, warns):
    import warnings
    from citkid import qt_compat
    app = _StubApp(screen)
    with patch.object(qt_compat._QtWidgets.QApplication, 'instance',
                      return_value=app), \
         warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert qt_compat.get_qapp() is app
    assert any('high-DPI' in str(w.message) for w in caught) == warns


@pytest.mark.parametrize('size, expected', [
    (None, (800, 640)),           # frac of the screen
    ((600, 400), (600, 400)),     # preferred size fits
    ((1500, 850), (800, 640)),    # preferred size clamped to the screen
])
def test_fit_window_to_screen(qapp, size, expected):
    """Size the window within frac of the screen and centre it there."""
    from pyqtgraph.Qt import QtCore, QtWidgets
    from citkid import qt_compat
    win = QtWidgets.QWidget()
    with patch.object(qt_compat, 'available_screen_geometry',
                      return_value=QtCore.QRect(0, 0, 1000, 800)):
        result = qt_compat.fit_window_to_screen(win, frac=0.8, size=size)
    assert result == expected
    assert (win.width(), win.height()) == expected
    assert win.x() == (1000 - expected[0]) // 2
    assert win.y() == (800 - expected[1]) // 2
    win.close()


@pytest.mark.parametrize('size, expected', [
    ((600, 700), (600, 700)),     # tall content fits within the full height
    ((600, 900), (600, 760)),     # capped at screen height minus the margin
])
def test_fit_window_to_screen_height_margin(qapp, size, expected):
    """With height_margin, the height may use the whole screen minus it."""
    from pyqtgraph.Qt import QtCore, QtWidgets
    from citkid import qt_compat
    win = QtWidgets.QWidget()
    with patch.object(qt_compat, 'available_screen_geometry',
                      return_value=QtCore.QRect(0, 0, 1000, 800)):
        result = qt_compat.fit_window_to_screen(win, frac=0.8, size=size,
                                                height_margin=40)
    assert result == expected
    # The frame (title bar included) is centred inside the screen.
    assert win.y() == (800 - expected[1] - 40) // 2
    win.close()


def test_scroll_area_content_height(qapp):
    """The needed height is the content's minimum height plus the frame."""
    from pyqtgraph.Qt import QtWidgets
    from citkid import qt_compat
    scroll = QtWidgets.QScrollArea()
    assert qt_compat.scroll_area_content_height(scroll) == 0

    content = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(content)
    for height in (150, 250):
        child = QtWidgets.QWidget()
        child.setMinimumHeight(height)
        layout.addWidget(child)
    scroll.setWidget(content)

    expected = content.minimumSizeHint().height() + 2 * scroll.frameWidth()
    assert qt_compat.scroll_area_content_height(scroll) == expected
    assert expected >= 400
    scroll.close()


# ---------------------------------------------------------------------------
# run_responsive
# ---------------------------------------------------------------------------

def test_run_responsive_keeps_processing_events(qapp):
    """
    Timers (repaints, OS pings) keep running while the work runs off-thread.
    """
    import threading
    import time
    from citkid import qt_compat
    from pyqtgraph.Qt import QtCore

    ticks, threads = [], []
    timer = QtCore.QTimer()
    timer.timeout.connect(lambda: ticks.append(qt_compat.responsive_busy()))
    timer.start(10)

    def work(a, b=0):
        threads.append(threading.current_thread() is threading.main_thread())
        time.sleep(0.3)
        return a + b

    try:
        assert qt_compat.run_responsive(work, 1, b=2) == 3
    finally:
        timer.stop()
    assert threads == [False]                 # ran off the GUI thread
    assert len(ticks) >= 5 and all(ticks)     # events processed meanwhile
    assert not qt_compat.responsive_busy()


def test_run_responsive_defers_user_input(qapp, monkeypatch):
    """
    Events are processed with ExcludeUserInputEvents, so real mouse and
    keyboard input waits until the work is done (no re-entrant clicks).
    Posted test events aren't spontaneous input, so the flag is checked.
    """
    import time
    from citkid import qt_compat
    from pyqtgraph.Qt import QtCore

    flags = []
    original = qapp.processEvents
    monkeypatch.setattr(qapp, 'processEvents',
                        lambda *a: (flags.append(a), original(*a))[1])

    qt_compat.run_responsive(time.sleep, 0.1)

    expected = QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
    assert flags and all(a == (expected,) for a in flags)


def test_run_responsive_reraises_and_runs_directly_off_main_thread(qapp):
    import threading
    from citkid import qt_compat

    with pytest.raises(ValueError, match='boom'):
        qt_compat.run_responsive(
            lambda: (_ for _ in ()).throw(ValueError('boom'))
        )
    assert not qt_compat.responsive_busy()

    seen = []
    worker = threading.Thread(target=lambda: seen.append(
        qt_compat.run_responsive(lambda: threading.current_thread().name)))
    worker.start()
    worker.join()
    assert seen == [worker.name]  # nested in a thread: no new thread


# ---------------------------------------------------------------------------
# Layout sizing helpers
# ---------------------------------------------------------------------------

def test_scroll_area_min_width_adds_scrollbar_and_frame(qapp):
    """
    Check the width is the content's minimum plus scrollbar and frame, and
    0 without content.
    """
    from pyqtgraph.Qt import QtWidgets
    from citkid.qt_compat import scroll_area_min_width

    scroll = QtWidgets.QScrollArea()
    assert scroll_area_min_width(scroll) == 0
    content = QtWidgets.QWidget()
    QtWidgets.QVBoxLayout(content).addWidget(QtWidgets.QLabel('x' * 40))
    scroll.setWidget(content)
    extra = (scroll.verticalScrollBar().sizeHint().width()
             + 2 * scroll.frameWidth())
    assert scroll_area_min_width(scroll) == (
        content.minimumSizeHint().width() + extra)


def test_vbox_height_for_width_wraps_text_and_uses_overrides(qapp):
    """
    Check that wrapped labels get taller at narrow widths and overrides
    replace measured heights.
    """
    from pyqtgraph.Qt import QtWidgets
    from citkid.qt_compat import vbox_height_for_width

    widget = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(widget)
    label = QtWidgets.QLabel(' '.join(['word'] * 60))
    label.setWordWrap(True)
    fixed = QtWidgets.QWidget()
    fixed.setFixedHeight(40)
    layout.addWidget(label)
    layout.addWidget(fixed)

    narrow = vbox_height_for_width(layout, 150)
    wide = vbox_height_for_width(layout, 2000)
    assert narrow > wide
    overridden = vbox_height_for_width(layout, 2000, overrides={fixed: 140})
    assert overridden == wide + 100


def test_describe_display_reports_screens_and_fonts(qapp, capsys):
    from citkid import qt_compat
    report = qt_compat.describe_display()
    assert report == capsys.readouterr().out.rstrip('\n')
    for text in ('Qt platform plugin', 'Qt binding used by pyqtgraph: PyQt5',
                 'screen', 'logical DPI', 'default font', 'palette'):
        assert text in report
    assert qt_compat.describe_display(print_report=False) == report


def test_citkid_uses_pyqt5():
    """
    Importing the package (not the repo-root module pytest uses) pins PyQt5.
    """
    import os
    import subprocess
    import sys
    code = '; '.join([
        'import os, citkid, pyqtgraph.Qt',
        "print(citkid.__file__, os.environ['PYQTGRAPH_QT_LIB'], "
        "pyqtgraph.Qt.QT_LIB)",
    ])
    env = {k: v for k, v in os.environ.items() if k != 'PYQTGRAPH_QT_LIB'}
    result = subprocess.run([sys.executable, '-c', code], capture_output=True,
                            text=True, env=env)
    assert result.returncode == 0, result.stderr
    path, env_value, lib = result.stdout.split()
    assert os.path.exists(os.path.join(os.path.dirname(path), 'qt_compat.py'))
    assert (env_value, lib) == ('PyQt5', 'PyQt5')


def test_qt_compat_refuses_another_binding():
    """pyqtgraph imported (on another binding) before citkid: a clear error."""
    import subprocess
    import sys
    code = '; '.join([
        'import pyqtgraph.Qt',
        "pyqtgraph.Qt.QT_LIB = 'PyQt6'",  # as if imported first by rfmux
        'import citkid.qt_compat',
    ])
    result = subprocess.run([sys.executable, '-c', code], capture_output=True,
                            text=True)
    assert result.returncode != 0
    assert 'ImportError' in result.stderr
    assert 'needs PyQt5, but pyqtgraph is using PyQt6' in result.stderr



def test_citkid_keeps_rfmux_from_loading_pyqt6():
    """
    Importing the package sets CRS_EMBEDDED, so importing rfmux (via
    citkid.crs) skips its periscope GUI and PyQt6 stays unloaded.
    """
    import os
    import subprocess
    import sys
    code = '; '.join([
        'import os, sys, citkid, citkid.crs.instrument',
        "print(os.environ.get('CRS_EMBEDDED'), 'PyQt6' in sys.modules, "
        "'rfmux.tools.periscope' in sys.modules)",
    ])
    env = {k: v for k, v in os.environ.items() if k != 'CRS_EMBEDDED'}
    result = subprocess.run([sys.executable, '-c', code], capture_output=True,
                            text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ['1', 'False', 'False']


def test_get_qapp_refuses_to_create_app_with_pyqt6_loaded():
    """Another Qt binding loaded: a clear error instead of a segfault."""
    import sys
    from citkid import qt_compat
    with patch.object(qt_compat._QtWidgets.QApplication, 'instance',
                      return_value=None), \
         patch.object(qt_compat._pg, 'mkQApp') as mk, \
         patch.dict(sys.modules, {'PyQt6': object()}):
        with pytest.raises(RuntimeError, match='PyQt6 is also loaded'):
            qt_compat.get_qapp()
    mk.assert_not_called()


def test_format_sci():
    from citkid.qt_compat import format_sci
    assert format_sci(120000., 1) == '1.2e5'
    assert format_sci(3e-5, 0) == '3e-5'
    assert format_sci(-2.5e-7, 1) == '-2.5e-7'
    assert format_sci(0., 2) == '0'


def test_plain_axis_item_tick_strings():
    """
    Ticks are plain numbers (no SI prefix on the label): fixed notation
    between 1e-4 and 1e4, scientific beyond, with enough digits to tell
    the ticks apart; log mode is pyqtgraph's.
    """
    import pyqtgraph as pg
    from citkid.qt_compat import PlainAxisItem, get_qapp
    get_qapp('citkid-qt-compat-tests')
    ax = PlainAxisItem('left')
    assert not ax.autoSIPrefix
    # Values in the hundreds with a 0.001 scale (what the default axis
    # shows as "(x0.001)") come out as plain decimals
    assert ax.tickStrings([100., 200., 300.], 0.001, 100.) == \
        ['0.1', '0.2', '0.3']
    assert ax.tickStrings([0.15, 0.2, 0.25], 1., 0.05) == \
        ['0.15', '0.20', '0.25']
    assert ax.tickStrings([0., 2000., 4000.], 1., 2000.) == \
        ['0', '2000', '4000']
    assert ax.tickStrings([0.0005, 0.001], 1., 0.0005) == ['0.0005', '0.0010']
    # Scientific notation at 1e4 and above, and below 1e-4
    assert ax.tickStrings([10000., 12000., 14000.], 1., 2000.) == \
        ['1.0e4', '1.2e4', '1.4e4']
    assert ax.tickStrings([0., 1e5, 2e5], 1., 1e5) == ['0', '1e5', '2e5']
    assert ax.tickStrings([2e-5, 4e-5, 6e-5], 1., 2e-5) == \
        ['2e-5', '4e-5', '6e-5']
    assert ax.tickStrings([-3e-6, -2e-6], 1., 1e-6) == ['-3e-6', '-2e-6']
    # Log mode is pyqtgraph's; an odd spacing still gives numbers
    plain = pg.AxisItem('left')
    ax.setLogMode(True)
    plain.setLogMode(True)
    assert ax.tickStrings([1., 2., 3.], 1., 1.) == \
        plain.tickStrings([1., 2., 3.], 1., 1.)
    ax.setLogMode(False)
    assert ax.tickStrings([1., 2.5], 1., 0.) == ['1', '2.5']
    assert ax.tickStrings([], 1., 1.) == []


def test_light_theme_darkens_pale_plot_colors():
    """
    With the light theme every pen and brush made through pyqtgraph is
    readable on white: pale colours are darkened and saturated, white,
    black and dark colours are kept, and the dark theme restores
    pyqtgraph's own colours.
    """
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtGui
    from citkid import qt_compat

    def rgb(c):
        return (c.red(), c.green(), c.blue(), c.alpha())

    try:
        qt_compat.set_theme(True)
        pale = pg.mkPen((100, 180, 255)).color()
        assert pale.valueF() <= 0.72 and pale.saturationF() >= 0.85
        assert pale.hue() == QtGui.QColor(100, 180, 255).hue()
        yellow = pg.mkPen('y', width = 2).color()
        assert yellow.valueF() <= 0.72 and yellow.blue() == 0
        grey = pg.mkBrush((150, 150, 150, 120)).color()
        assert grey.red() == grey.green() == grey.blue() <= 115
        assert grey.alpha() == 120
        assert rgb(pg.mkBrush('w').color()) == (255, 255, 255, 255)
        assert rgb(pg.mkPen('k').color()) == (0, 0, 0, 255)
        assert rgb(pg.mkPen((255, 80, 80)).color()) == (255, 80, 80, 255)
        assert rgb(pg.mkColor((0, 0, 255, 50))) == (0, 0, 255, 50)
        assert pg.functions.mkColor is qt_compat._mk_color_light
    finally:
        qt_compat.set_theme(False)
    assert pg.functions.mkColor is qt_compat._MKCOLOR
    assert rgb(pg.mkPen((100, 180, 255)).color()) == (100, 180, 255, 255)


def test_install_desktop_entry(qapp, tmp_path):
    """
    The Linux desktop entry names the icon and the window class, is
    written once, and falls back to a saved drawing without icon.png.
    """
    from citkid import qt_compat
    path, written = qt_compat.install_desktop_entry(home = tmp_path)
    assert written and path.endswith('citkid.desktop')
    text = open(path, encoding = 'utf-8').read()
    assert text.startswith('[Desktop Entry]')
    assert f'Icon={qt_compat.ICON_PATH}' in text
    assert 'StartupWMClass=citkid' in text and 'NoDisplay=true' in text
    assert qt_compat.install_desktop_entry(home = tmp_path) == (path, False)
    with patch.object(qt_compat, 'ICON_PATH', str(tmp_path / 'none.png')):
        path2, written = qt_compat.install_desktop_entry(home = tmp_path)
    assert written and path2 == path
    saved = (tmp_path / '.local' / 'share' / 'icons' / 'hicolor' / '256x256'
             / 'apps' / 'citkid.png')
    assert saved.exists() and f'Icon={saved}' in open(path).read()
    # Linux: the application is named for the entry's window class
    with patch.object(qt_compat._sys, 'platform', 'linux'), \
            patch.object(qt_compat, 'install_desktop_entry',
                         return_value = ('x', False)) as inst:
        qt_compat.set_app_icon(qapp)
    assert inst.called and qapp.applicationName() == 'citkid'
    assert qapp.desktopFileName() == 'citkid'


def test_log_axis_item_ticks(qapp):
    """
    LogAxisItem: one tick per decade, labelled 1e-17, 1e-16, ... (or
    1, 10, 100 with fmt 'g'), and no SI-prefix scaling of the label.
    """
    from citkid.qt_compat import LogAxisItem
    axis = LogAxisItem('left')
    ticks = axis.logTickValues(-17.3, -14.6, 300, [])
    assert ticks == [(1.0, [-17.0, -16.0, -15.0])]
    assert axis.logTickStrings([-17., -16., -15.], 1., 1.) == [
        '1e-17', '1e-16', '1e-15']
    assert axis.autoSIPrefix is False
    axis = LogAxisItem('bottom', fmt = 'g')
    assert axis.logTickStrings([0., 1., 2.], 1., 1.) == ['1', '10', '100']
    # Less than a decade in view: the decades on either side
    assert axis.logTickValues(1.2, 1.8, 300, []) == [(1.0, [1.0, 2.0])]
