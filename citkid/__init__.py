"""citkid package metadata."""

import os as _os

# citkid's Qt code is written and tested for PyQt5, the binding pinned in
# pyproject.toml. rfmux also installs PyQt6, which pyqtgraph would
# otherwise prefer. This only takes effect if pyqtgraph is imported after
# citkid (``citkid.qt_compat`` checks).
_os.environ['PYQTGRAPH_QT_LIB'] = 'PyQt5'
# Importing rfmux also imports its periscope GUI, which loads PyQt6. Two Qt
# major versions in one process crash (segfault) when the QApplication is
# created, so tell rfmux to skip periscope (its switch for running on the
# board, where PyQt6 is absent; rfmux.tools checks it on import). citkid
# never uses periscope. This only works if rfmux is imported after citkid.
_os.environ.setdefault('CRS_EMBEDDED', '1')


def _preload_msvc_runtime():
    """
    On Windows, load the system's Microsoft C++ runtime DLLs into the
    process before anything imports PyQt5.

    The PyQt5 wheel bundles an old copy of the runtime (14.26) in
    PyQt5/Qt5/bin. Once Qt loads it, Windows reuses it for every later
    module that needs a DLL of the same name, and newer torch builds fail
    to start on it ("WinError 1114 ... c10.dll") when torch is imported
    after Qt. Loading the system copy first (installed and updated by the
    Visual C++ Redistributable) makes Qt and torch both use that one. This
    only works if citkid is imported before PyQt5.

    Returns:
    handles (list): the loaded DLLs, kept so they stay loaded. Empty off
        Windows, or if a DLL is missing or fails to load.
    """
    import sys
    if sys.platform != 'win32':
        return []
    import ctypes
    system32 = _os.path.join(_os.environ.get('SystemRoot', r'C:\Windows'),
                             'System32')
    handles = []
    for name in ('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll',
                 'msvcp140_1.dll', 'msvcp140_2.dll', 'concrt140.dll'):
        path = _os.path.join(system32, name)
        if not _os.path.exists(path):
            continue
        try:
            handles.append(ctypes.WinDLL(path))
        except OSError:
            pass
    return handles


_MSVC_RUNTIME = _preload_msvc_runtime()

try:
    from importlib.metadata import PackageNotFoundError, version
except ImportError:  # pragma: no cover - fallback for older Python
    from importlib_metadata import PackageNotFoundError, version

def _read_pyproject_version():
    """
    Read the package version from pyproject.toml.

    Returns:
    version (str): the version in pyproject.toml, or '0.0' if the file or
        version is missing.
    """
    try:
        import tomllib
    except ImportError:  # pragma: no cover
        import tomli as tomllib

    from pathlib import Path

    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if not pyproject_path.exists():
        return "0.0"
    with pyproject_path.open("rb") as handle:
        data = tomllib.load(handle)
    return data.get("project", {}).get("version", "0.0")


_pyproject_version = _read_pyproject_version()
if _pyproject_version != "0.0":
    __version__ = _pyproject_version
else:
    try:
        __version__ = version("citkid")
    except PackageNotFoundError:  # pragma: no cover
        __version__ = "0.0"


def code_info(package_dir = None):
    """
    Describe the citkid code in use: its version and, in a git
    checkout, the commit it runs from. Saved with every group the DAQ
    and analysis steps create (``daq_layout``), since the version
    number alone does not tell the code apart while it changes.

    Parameters:
    package_dir (str or None): the folder to ask git about. None
        (default): citkid's own folder.

    Returns:
    info (dict): ``version`` (``__version__``); ``commit`` (the full
        hash), ``branch``, ``commit_date`` (ISO 8601) and ``dirty``
        (True if tracked files are modified) when the folder is in a
        git checkout with git installed, else None each.
    """
    import subprocess
    folder = _os.path.dirname(_os.path.abspath(__file__)) \
        if package_dir is None else str(package_dir)
    info = dict(version = __version__, commit = None, branch = None,
                commit_date = None, dirty = None)

    def git(*args):
        """
        Run a git command in the folder.

        Parameters:
        *args (str): the arguments after ``git``.

        Returns:
        out (str): its output, stripped.
        """
        out = subprocess.run(['git', '-C', folder, *args], check = True,
                             capture_output = True, timeout = 10)
        return out.stdout.decode('utf-8', 'replace').strip()

    try:
        info['commit'] = git('rev-parse', 'HEAD')
        info['branch'] = git('rev-parse', '--abbrev-ref', 'HEAD')
        info['commit_date'] = git('log', '-1', '--format=%cI')
        info['dirty'] = bool(git('status', '--porcelain',
                                 '--untracked-files=no'))
    except Exception:
        pass
    return info


CODE_INFO = code_info()
