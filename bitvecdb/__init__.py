"""BitVecDB Python package wrapping the native C++17 `_bitvecdb` pybind11 extension."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_BUILD_DIR = _PKG_DIR / "build"

if os.name == "nt" and hasattr(os, "add_dll_directory"):
    _gxx = shutil.which("g++")
    _candidates = [Path(_gxx).parent] if _gxx else []
    _candidates.append(Path(r"C:\msys64\mingw64\bin"))
    for _dir in _candidates:
        if _dir.exists():
            os.add_dll_directory(str(_dir))

if _BUILD_DIR.exists() and str(_BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(_BUILD_DIR))

from _bitvecdb import BitVecEngine  # type: ignore[import-not-found]  # noqa: E402

__all__ = ["BitVecEngine"]
