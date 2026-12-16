"""Shared hidden-Tk fixture for the library UI tests (not a test module)."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def tk_root():
    """One hidden Tk interpreter shared by all UI tests in this process.

    This Windows uv/embedded Tcl build intermittently fails to reload its own
    Tcl library after a previous root was destroyed in the same process.
    """
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    yield root
    try:
        root.destroy()
    except Exception:
        pass
