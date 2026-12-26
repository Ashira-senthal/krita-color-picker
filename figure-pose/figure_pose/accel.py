"""Optional numpy acceleration.

Krita's Python bundles numpy on most installs; when it is missing every caller
falls back to the pure-Python path, so the plugin still works without it.
"""
try:
    import numpy as _np
except Exception:                                    # pragma: no cover
    _np = None

np = _np


def available():
    return _np is not None
