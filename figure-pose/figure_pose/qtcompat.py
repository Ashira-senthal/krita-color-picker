"""PyQt5 (Krita 5) / PyQt6 (Krita 6) compatibility layer.

Krita 5 ships PyQt5, Krita 6 ships PyQt6, and PyQt6 removed unscoped enum
access (Qt.AlignCenter -> Qt.AlignmentFlag.AlignCenter).  Resolving the names
once here keeps the docker readable and lets one file run on both.
"""
try:                                                   # Krita 6
    from PyQt6 import QtCore, QtGui, QtWidgets          # noqa: F401
    from PyQt6.QtCore import Qt
    PYQT6 = True
except ImportError:                                    # Krita 5
    from PyQt5 import QtCore, QtGui, QtWidgets          # noqa: F401
    from PyQt5.QtCore import Qt
    PYQT6 = False

_GROUPS = (
    "AlignmentFlag", "Orientation", "MouseButton", "MouseButtons", "PenStyle",
    "RenderHint",
    "PenCapStyle", "Format", "SizePolicy", "Painter", "AspectRatioMode",
    "TransformationMode", "KeyboardModifier", "Shape", "WindowType",
    "FocusPolicy", "TextInteractionFlag", "ItemDataRole", "ScrollBarPolicy",
    "ToolButtonStyle", "CheckState", "ContextMenuPolicy", "CursorShape",
    "Key", "DropAction", "DialogCode",    "FillRule", "BrushStyle", "Policy",
    "WidgetAttribute", "FocusReason",
)


def const(ns, name):
    """Get an enum member by bare name from either Qt binding."""
    try:
        return getattr(ns, name)
    except AttributeError:
        pass
    for group in _GROUPS:
        holder = getattr(ns, group, None)
        if holder is not None:
            member = getattr(holder, name, None)
            if member is not None:
                return member
    raise AttributeError("%r has no enum %r" % (ns, name))


# --- QtCore.Qt ------------------------------------------------------------
AlignLeft = const(Qt, "AlignLeft")
AlignRight = const(Qt, "AlignRight")
AlignCenter = const(Qt, "AlignCenter")
AlignHCenter = const(Qt, "AlignHCenter")
AlignVCenter = const(Qt, "AlignVCenter")
AlignTop = const(Qt, "AlignTop")
Horizontal = const(Qt, "Horizontal")
Vertical = const(Qt, "Vertical")
LeftButton = const(Qt, "LeftButton")
MiddleButton = const(Qt, "MiddleButton")
RightButton = const(Qt, "RightButton")
ShiftModifier = const(Qt, "ShiftModifier")
ControlModifier = const(Qt, "ControlModifier")
KeepAspectRatio = const(Qt, "KeepAspectRatio")
SmoothTransformation = const(Qt, "SmoothTransformation")
FastTransformation = const(Qt, "FastTransformation")
UserRole = const(Qt, "UserRole")
NoPen = const(Qt, "NoPen")
PenStyleSolid = const(Qt, "SolidLine")
DotLine = const(Qt, "DotLine")
WaitCursor = const(Qt, "WaitCursor")
ArrowCursor = const(Qt, "ArrowCursor")
CrossCursor = const(Qt, "CrossCursor")
OpenHandCursor = const(Qt, "OpenHandCursor")
ClosedHandCursor = const(Qt, "ClosedHandCursor")

# --- QtGui ----------------------------------------------------------------
Format_ARGB32 = const(QtGui.QImage, "Format_ARGB32")
Format_RGBA8888 = const(QtGui.QImage, "Format_RGBA8888")
QPixmap = QtGui.QPixmap
Antialiasing = const(QtGui.QPainter, "Antialiasing")
SmoothPixmap = const(QtGui.QPainter, "SmoothPixmapTransform")

# --- QtWidgets ------------------------------------------------------------
SizeExpanding = const(QtWidgets.QSizePolicy, "Expanding")
SizePreferred = const(QtWidgets.QSizePolicy, "Preferred")
SizeFixed = const(QtWidgets.QSizePolicy, "Fixed")
SizeMinimum = const(QtWidgets.QSizePolicy, "Minimum")

PyQt6 = PYQT6

__all__ = [n for n in dir() if not n.startswith("_")]
