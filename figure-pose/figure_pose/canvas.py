"""The figure drawn on the Krita canvas itself, posed with the mouse.

Krita's Python API has no canvas decoration hook, so this does the next best
thing: a plain Qt widget is parented *to Krita's canvas widget* and positioned
over the square the figure occupies.  Being a child of the canvas widget means
it stacks, moves and zooms with the drawing, and no window manager is involved
(which matters on Wayland, where a plugin cannot place a top-level window).

It is only shown while the **Select Shapes** tool is active.  Pick any paint
tool and the widget hides, so the canvas is yours again and nothing is eaten.

Everything here is defensive: if Krita's canvas cannot be found, or the canvas
is rotated/mirrored (where a wrong guess would put the handles in the wrong
place), the preview simply hides and the docker keeps working on its own.
"""
import traceback

from krita import Krita

from . import render
from .qtcompat import (
    QtCore, QtGui, QtWidgets, Qt,
    AlignCenter, Antialiasing, ArrowCursor, ClosedHandCursor, OpenHandCursor,
    Format_ARGB32, LeftButton, MiddleButton, RightButton, SmoothPixmap,
    const,
)

HANDLE_RADIUS = 12.0     # grab radius in canvas pixels
TICK_MS = 120            # how often the canvas is checked for tool / zoom
SETTLE_TRIS = 14000      # preview mesh used for the on-canvas picture
DRAG_TRIS = 5000
MIN_IMAGE = 240          # rendered pixels behind the on-canvas figure
MAX_IMAGE = 1024
MAX_DRAG_IMAGE = 520
TOOL_NAMES = ("select shapes", "select shape")


def _action_class():
    """QAction is in QtGui on Qt 6 and in QtWidgets on Qt 5."""
    for holder in (QtGui, QtWidgets):
        action = getattr(holder, "QAction", None)
        if action is not None:
            return action
    return None


# --------------------------------------------------------------------------
# image pixel -> canvas widget pixel
# --------------------------------------------------------------------------
def image_transform(center, zoom, preferred):
    """QTransform mapping image pixels to pixels inside the canvas widget.

    *center* is the middle of the canvas widget, *preferred* the image pixel
    Krita keeps at that middle (``Canvas.preferredCenter()``).  One image pixel
    is ``zoom`` widget pixels at ``Canvas.zoomLevel()``; there is no rotation or
    mirror factor here because both of those disable the preview.
    """
    t = QtGui.QTransform()
    t.translate(center.x(), center.y())
    t.scale(float(zoom), float(zoom))
    t.translate(-preferred.x(), -preferred.y())
    return t


def active_view():
    try:
        window = Krita.instance().activeWindow()
        if window is None:
            return None
        return window.activeView()
    except Exception:
        return None


def _canvas_in(root):
    """The Kis*Canvas* widget Krita paints the image into, if it is there."""
    if root is None:
        return None
    try:
        for area in root.findChildren(QtWidgets.QAbstractScrollArea):
            viewport = area.viewport()
            if viewport is None:
                continue
            for child in viewport.children():
                try:
                    name = child.metaObject().className()
                except Exception:
                    continue
                if name.startswith("Kis") and "Canvas" in name:
                    return child
    except Exception:
        pass
    try:
        for child in root.findChildren(QtWidgets.QWidget):
            try:
                name = child.metaObject().className()
            except Exception:
                continue
            if name.startswith("Kis") and "Canvas" in name:
                return child
    except Exception:
        pass
    return None


def canvas_widget(view):
    """The widget that draws the image for *view* (works in Krita 6)."""
    try:
        window = view.window()
        qwindow = window.qwindow()
    except Exception:
        return None
    if qwindow is None:
        return None
    # Krita keeps one canvas per view inside an MDI subwindow; find the one
    # that belongs to *this* view so a split view does not draw in the wrong
    # place.
    try:
        area = qwindow.centralWidget().findChild(QtWidgets.QMdiArea)
        if area is not None:
            for candidate, sub in zip(window.views(), area.subWindowList()):
                if candidate == view and sub.widget() is not None:
                    found = _canvas_in(sub.widget())
                    if found is not None:
                        return found
    except Exception:
        pass
    found = _canvas_in(qwindow.centralWidget() or qwindow)
    if found is not None:
        return found
    return _canvas_in(qwindow)


def _event_pos(event):
    try:
        return event.position()
    except Exception:
        return QtCore.QPointF(event.pos())


# --------------------------------------------------------------------------
# the widget that sits on the canvas
# --------------------------------------------------------------------------
class Overlay(QtWidgets.QWidget):
    """Shows the rendered figure and its handles; forwards the mouse."""

    def __init__(self, preview):
        super(Overlay, self).__init__()
        self.preview = preview
        self._mode = None
        self._last = None
        self.setMouseTracking(True)
        try:
            self.setAttribute(const(Qt, "WA_TranslucentBackground"), True)
        except Exception:
            pass
        try:
            self.setAttribute(const(Qt, "WA_NoSystemBackground"), True)
        except Exception:
            pass
        self.setCursor(ArrowCursor)

    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(Antialiasing, True)
        try:
            self.preview.paint(painter)
        except Exception:
            traceback.print_exc()
        painter.end()

    # ------------------------------------------------------------------
    def mousePressEvent(self, event):
        event.accept()
        button = event.button()
        if button == LeftButton:
            name = self.preview.handle_at(_event_pos(event))
            if name:
                self._mode = "pose"
                self.setCursor(ClosedHandCursor)
                self.preview.begin_drag(name)
                return
            self._mode = "orbit"
            self._last = _event_pos(event)
            self.setCursor(ClosedHandCursor)
        elif button in (MiddleButton, RightButton):
            self._mode = "pan"
            self._last = _event_pos(event)
            self.setCursor(ClosedHandCursor)

    def mouseMoveEvent(self, event):
        event.accept()
        pos = _event_pos(event)
        if self._mode == "pose":
            self.preview.drag_to(pos)
            return
        if self._mode is None:
            name = self.preview.handle_at(pos)
            self.setCursor(OpenHandCursor if name else ArrowCursor)
            self.setToolTip(name or "")
            return
        if self._last is None:
            return
        dx = pos.x() - self._last.x()
        dy = pos.y() - self._last.y()
        self._last = pos
        owner = self.preview.owner
        if self._mode == "orbit":
            owner.orbit(dx * 0.5, -dy * 0.5)
        elif self._mode == "pan":
            owner.pan(dx, dy)

    def mouseReleaseEvent(self, event):
        event.accept()
        if self._mode == "pose":
            self.preview.end_drag()
        self._mode = None
        self._last = None
        self.setCursor(ArrowCursor)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.preview.owner.zoom_by(1.12 ** steps)
        event.accept()

    def mouseDoubleClickEvent(self, _event):
        self.preview.owner.reset_view()


# --------------------------------------------------------------------------
class CanvasPreview(QtCore.QObject):
    """Keeps an Overlay over the figure while Select Shapes is the tool."""

    def __init__(self, owner):
        super(CanvasPreview, self).__init__(owner)
        self.owner = owner
        self.enabled = True
        self.widget = None
        self._canvas = None
        self._image = None
        self._image_key = None
        self._screens = {}
        self._render_size = MIN_IMAGE
        self._rect = QtCore.QRectF()
        self._tf = None              # image px -> canvas widget px
        self._tf_local = None        # image px -> overlay-local px
        self._tool_action = None
        self._tries = 0
        self._dragging = False
        self._message = ""
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self.tick)
        self._timer.start()

    # ------------------------------------------------------------------
    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        if not self.enabled:
            self.hide()

    def say(self, text):
        if text != self._message:
            self._message = text
            try:
                self.owner._say(text)
            except Exception:
                pass

    def hide(self):
        if self.widget is not None and self.widget.isVisible():
            self.widget.hide()

    # ------------------------------------------------------------------
    def _shapes_tool_active(self):
        """True while the 'Select Shapes' tool is the active one.

        Krita does not expose the tool manager to scripts, so the tool is read
        off its own action: tool actions are checkable and the active one is
        the checked one.  Several places are searched because the action only
        exists in some of them depending on the Krita version.
        """
        if not self._tool_action:
            # the toolbox may not exist on the first tick, so keep looking
            self._tries += 1
            if self._tool_action is None or self._tries % 12 == 0:
                found = self._find_tool_action()
                self._tool_action = found if found is not None else False
        action = self._tool_action
        if not action:
            return False
        try:
            return bool(action.isChecked())
        except Exception:
            return False

    def _find_tool_action(self):
        candidates = []
        try:
            candidates.extend(Krita.instance().actions() or [])
        except Exception:
            pass
        qwindow = None
        try:
            view = active_view()
            if view is not None:
                qwindow = view.window().qwindow()
        except Exception:
            qwindow = None
        action_class = _action_class()
        if qwindow is not None and action_class is not None:
            try:
                candidates.extend(qwindow.findChildren(action_class))
            except Exception:
                pass
            try:
                for button in qwindow.findChildren(QtWidgets.QToolButton):
                    candidates.append(button)
            except Exception:
                pass
        loose = None
        for obj in candidates:
            try:
                if isinstance(obj, QtWidgets.QToolButton):
                    text = " ".join([obj.text() or "", obj.toolTip() or ""])
                    probe = obj
                elif action_class is not None and isinstance(obj, action_class):
                    text = " ".join([obj.text() or "", obj.toolTip() or ""])
                    probe = obj
                else:
                    continue
            except Exception:
                continue
            text = text.replace("&", " ").lower()
            if not any(name in text for name in TOOL_NAMES):
                continue
            try:
                if probe.isCheckable():
                    return probe
            except Exception:
                pass
            loose = loose or probe
        return loose

    def _ensure_widget(self, canvas):
        if self.widget is None:
            self.widget = Overlay(self)
        if self.widget.parentWidget() is not canvas:
            self.widget.setParent(canvas)
        return self.widget

    # ------------------------------------------------------------------
    def tick(self):
        """Cheap poll: is the tool right, where is the figure, redraw if stale."""
        try:
            self._tick()
        except Exception:
            self.hide()
            self.say("Canvas preview stopped: "
                     + traceback.format_exc(limit=1).replace("\n", " ")[:220])

    def _tick(self):
        owner = self.owner
        if not self.enabled or getattr(owner, "rig", None) is None:
            self.hide()
            return
        if not self._shapes_tool_active():
            self.hide()
            self.say("")
            return
        view = active_view()
        if view is None or view.document() is None:
            self.hide()
            return
        canvas = view.canvas()
        if canvas is None or not hasattr(canvas, "preferredCenter"):
            self.hide()
            self.say("On-canvas posing needs Krita 6 (use the docker here).")
            return
        widget = canvas_widget(view)
        if widget is None:
            self.hide()
            self.say("Could not find the canvas widget; using the docker only.")
            return
        self._ensure_widget(widget)
        if not self._place(view, canvas, widget):
            self.hide()
            return
        if not self.widget.isVisible():
            self.widget.show()
        self.widget.raise_()
        if self._stale():
            self.widget.update()

    # ------------------------------------------------------------------
    def _place(self, view, canvas, widget):
        if self.widget is None:
            return False
        document = view.document()
        try:
            zoom = float(canvas.zoomLevel())
        except Exception:
            return False
        if zoom <= 0.0:
            return False
        try:
            if float(canvas.rotation()) % 360.0:
                self.say("Canvas preview hides while the canvas is rotated.")
                return False
            if canvas.mirror():
                self.say("Canvas preview hides while the canvas is mirrored.")
                return False
        except Exception:
            pass
        preferred = canvas.preferredCenter()
        if preferred is None:
            return False

        size = widget.size()
        if size.width() < 8 or size.height() < 8:
            return False
        center = QtCore.QPointF(size.width() * 0.5, size.height() * 0.5)
        tf = image_transform(center, zoom, preferred)

        side = float(max(64, min(int(self.owner.size_spin.value()),
                                 document.width(), document.height())))
        rect = QtCore.QRectF((document.width() - side) * 0.5,
                             (document.height() - side) * 0.5, side, side)
        mapped = tf.mapRect(rect)
        if mapped.width() < 16.0 or mapped.height() < 16.0:
            return False
        margin = HANDLE_RADIUS
        geometry = mapped.adjusted(-margin, -margin, margin, margin).toAlignedRect()

        changed = (geometry != self.widget.geometry()
                   or self._tf != tf or self._rect != rect)
        self._rect = rect
        self._tf = tf
        shift = QtGui.QTransform()
        shift.translate(-geometry.x(), -geometry.y())
        self._tf_local = tf * shift          # Qt: map through tf, then shift
        if geometry != self.widget.geometry():
            self.widget.setGeometry(geometry)
        target = self._image_size(int(max(mapped.width(), mapped.height())))
        if target != self._render_size:
            self._render_size = target
            changed = True
        if changed:
            self._image_key = None           # force a redraw at the new geometry
        self._canvas = widget
        self.set_message_ok()
        return True

    def set_message_ok(self):
        if self._message:
            self.say("")

    def _image_size(self, screen_side):
        cap = MAX_DRAG_IMAGE if self._dragging else MAX_IMAGE
        target = max(MIN_IMAGE, min(cap, int(screen_side)))
        return int(round(target / 32.0) * 32) or MIN_IMAGE

    # ------------------------------------------------------------------
    def _stale(self):
        owner = self.owner
        key = (getattr(owner, "_serial", 0), self._render_size,
               self._dragging, owner.current_joint,
               tuple(sorted(owner.locked)))
        return key != self._image_key

    def ensure_image(self):
        if not self._stale():
            return
        owner = self.owner
        self._image_key = (getattr(owner, "_serial", 0), self._render_size,
                           self._dragging, owner.current_joint,
                           tuple(sorted(owner.locked)))
        rig = owner.rig
        if rig is None:
            self._image = None
            return
        size = self._render_size
        try:
            view = owner._view(size)
            if view is None:
                self._image = None
                return
            preview = rig.preview_rig(DRAG_TRIS if self._dragging else SETTLE_TRIS)
            buf, _covered, screens = render.render(
                preview, owner.pose, owner.props, view, size,
                mode=owner.mode(), min_area=0.35 if self._dragging else 0.0)
        except Exception:
            self._image = None
            self.say("Canvas render failed: "
                     + traceback.format_exc(limit=1).replace("\n", " ")[:220])
            return
        self._image = QtGui.QImage(bytes(buf), size, size, size * 4,
                                   Format_ARGB32).copy()
        self._screens = screens

    # ------------------------------------------------------------------
    def paint(self, painter):
        if self._tf_local is None or self.widget is None:
            return
        self.ensure_image()
        if self._image is None:
            return
        painter.setRenderHint(SmoothPixmap, True)
        painter.setTransform(self._tf_local)
        painter.drawImage(self._rect,
                          self._image,
                          QtCore.QRectF(0, 0, self._render_size, self._render_size))
        painter.resetTransform()

        owner = self.owner
        current = getattr(owner, "current_joint", None)
        locked = getattr(owner, "locked", set())
        painter.setRenderHint(Antialiasing, True)
        for name, (sx, sy, _depth) in self._screens.items():
            point = self._to_local(sx, sy)
            if name == current:
                fill = QtGui.QColor(255, 205, 70)
            elif name in locked:
                fill = QtGui.QColor(120, 220, 255)
            else:
                fill = QtGui.QColor(246, 246, 248)
            painter.setBrush(QtGui.QBrush(fill))
            painter.setPen(QtGui.QPen(QtGui.QColor(20, 20, 24, 220), 1))
            if name in locked:
                painter.drawRect(QtCore.QRectF(point.x() - 4, point.y() - 4, 8, 8))
            else:
                painter.drawEllipse(point, 4.5, 4.5)

    def _to_local(self, sx, sy):
        """Preview-pixel (0..render_size) -> overlay-local pixel."""
        ratio = self._rect.width() / max(float(self._render_size), 1.0)
        return self._tf_local.map(QtCore.QPointF(self._rect.x() + sx * ratio,
                                                 self._rect.y() + sy * ratio))

    def _to_render(self, pos):
        """Overlay-local pixel -> preview pixel, for the docker's drag maths."""
        if self._tf_local is None:
            return (0.0, 0.0)
        inverse, ok = self._tf_local.inverted()
        if not ok:
            return (0.0, 0.0)
        image_point = inverse.map(pos)
        ratio = max(float(self._render_size), 1.0) / max(self._rect.width(), 1e-6)
        return ((image_point.x() - self._rect.x()) * ratio,
                (image_point.y() - self._rect.y()) * ratio)

    # ------------------------------------------------------------------
    def handle_at(self, pos):
        if not self._screens or self._tf_local is None:
            return None
        best = None
        best_key = None
        for name, (sx, sy, depth) in self._screens.items():
            point = self._to_local(sx, sy)
            d = ((point.x() - pos.x()) ** 2 + (point.y() - pos.y()) ** 2) ** 0.5
            if d > HANDLE_RADIUS:
                continue
            key = (round(d / 3.0), d + depth * 2.0)
            if best_key is None or key < best_key:
                best, best_key = name, key
        return best

    def begin_drag(self, name):
        self._dragging = True
        self.owner.begin_drag(name)

    def drag_to(self, pos):
        x, y = self._to_render(pos)
        self.owner.drag_to(x, y, size=self._render_size)

    def end_drag(self):
        self._dragging = False
        self.owner.end_drag()
        self._image_key = None
