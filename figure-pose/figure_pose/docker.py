"""The Krita docker: a poseable 3D mannequin you draw from.

Layout
------
    [Load .glb] [Sample] [Save pose] [Load pose] [Undo]
    +------------------------------------------------+
    |  viewport: drag a joint dot to pose, drag empty |
    |  space to orbit, wheel to zoom, right drag pans |
    +------------------------------------------------+
    Pose | Hands | Camera | Body | Canvas      (tabs)
    status line

All 3D work happens on the GUI thread in pure Python; a full preview frame is
a few tens of milliseconds on a normal desktop, and a coarse frame is used
while dragging so the handle stays under the cursor.
"""
import math
import os
import time
import traceback

from krita import DockWidget, Krita

from . import glb, linalg, presets, render
from . import pose as posemod
from .qtcompat import (
    PyQt6, QtCore, QtGui, QtWidgets, Qt,
    AlignCenter, AlignLeft, AlignRight, AlignTop, Horizontal, Vertical,
    LeftButton, MiddleButton, RightButton, KeepAspectRatio, SmoothPixmap,
    SmoothTransformation, UserRole, Antialiasing, Format_ARGB32,
    SizeExpanding, SizeFixed, SizePreferred, ClosedHandCursor,
    OpenHandCursor, ArrowCursor, QPixmap,
)

PREVIEW = 400          # render size of a settled frame
DRAG_PREVIEW = 200     # render size while a handle is dragged
MIN_PREVIEW = 120      # never drop below this while dragging
HANDLE_RADIUS = 12.0   # grab radius in widget pixels
DRAG_MIN_AREA = 0.5    # skip triangles this small (px^2) while dragging
FRAME_BUDGET = 0.030   # aim for this long per drag frame, in seconds
# Hard triangle ceilings, so the cost of a drag frame does not depend on how
# dense the loaded model is: a 1M-triangle figure previews with the same few
# thousand triangles as a 20k one.
DRAG_TRIS = 4000
SETTLE_TRIS = 12000
MIN_SETTLE_TRIS = 4000

GRIP_NAMES = ("Open", "Relax", "Fist", "Point", "Pinch")


def package_dir():
    # Resolve symlinks so assets/ (a sibling of this module's real location)
    # is found even when the plugin is installed via a symlink in pykrita/.
    return os.path.dirname(os.path.realpath(__file__))


# The figures that ship with the plugin, in the order the picker shows them.
# Anything else dropped into assets/ is appended with its own file name.
BUNDLED = (("female_rigged.glb", "Female body"),
           ("doll_female.glb", "Female doll - ball joints"))


def asset_dir():
    for folder in (os.path.join(package_dir(), "assets"),
                   os.path.normpath(os.path.join(package_dir(), "..", "assets"))):
        if os.path.isdir(folder):
            return folder
    return ""


def bundled_figures():
    """[(label, path)] for every figure in assets/, named ones first."""
    folder = asset_dir()
    if not folder:
        return []
    present = set(f.lower() for f in os.listdir(folder)
                  if f.lower().endswith((".glb", ".gltf")))
    out, used = [], set()
    for filename, label in BUNDLED:
        if filename.lower() in present:
            out.append((label, os.path.join(folder, filename)))
            used.add(filename.lower())
    for filename in sorted(os.listdir(folder)):
        if filename.lower().endswith((".glb", ".gltf")) and filename.lower() not in used:
            pretty = os.path.splitext(filename)[0].replace("_", " ").strip()
            out.append((pretty[:1].upper() + pretty[1:], os.path.join(folder, filename)))
    return out


def figure_choices(store=None):
    """[(label, path)] for the picker: bundled figures first, then recent files.

    The models worth keeping one click away are usually not the bundled ones -
    they are whatever rigged files you opened last - so the picker lists both.
    """
    out, seen = [], set()
    for label, path in bundled_figures():
        key = os.path.abspath(path)
        seen.add(key)
        out.append((label, path))
    recents = store.recents() if store is not None else []
    for path in recents:
        key = os.path.abspath(path)
        if key in seen or not os.path.exists(path):
            continue
        seen.add(key)
        name = os.path.splitext(os.path.basename(path))[0]
        out.append((name[:1].upper() + name[1:], path))
    return out


def sample_model_path():
    """The first bundled figure; any .glb/.gltf dropped in assets/ also works."""
    figures = bundled_figures()
    return figures[0][1] if figures else ""


def _is_identity(mat3, eps=1e-6):
    for i in range(9):
        if abs(mat3[i] - linalg.IDENTITY3[i]) > eps:
            return False
    return True


def _bgra_to_qimage(buf, size):
    img = QtGui.QImage(buf, size, size, size * 4, Format_ARGB32)
    return img.copy()


class Viewport(QtWidgets.QWidget):
    """Shows the rendered frame and the grab handles on top of it."""

    def __init__(self, owner):
        super(Viewport, self).__init__()
        self.owner = owner
        self._pixmap = None
        self._screens = {}
        self._size = PREVIEW
        self._scale = 1.0
        self._off = (0.0, 0.0)
        self._mode = None
        self._last = None
        self.setMinimumSize(240, 240)
        self.setSizePolicy(SizeExpanding, SizeExpanding)
        self.setMouseTracking(True)
        self.setCursor(ArrowCursor)
        try:
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        except Exception:
            self.setFocusPolicy(Qt.StrongFocus)

    # ------------------------------------------------------------------
    def set_frame(self, pixmap, screens, size):
        self._pixmap = pixmap
        self._screens = screens
        self._size = size
        self.update()

    def clear(self):
        self._pixmap = None
        self._screens = {}
        self.update()

    # ------------------------------------------------------------------
    def _layout(self):
        w = max(self.width(), 1)
        h = max(self.height(), 1)
        side = min(w, h)
        scale = float(side) / max(self._size, 1)
        return scale, ((w - side) * 0.5, (h - side) * 0.5), side

    def _to_image(self, pos):
        scale, off, side = self._layout()
        if scale <= 0:
            return (0.0, 0.0)
        return ((pos.x() - off[0]) / scale, (pos.y() - off[1]) / scale)

    def _crowded_fingers(self):
        """Finger dots that would sit on top of their parent's dot.

        A hand holds fifteen joints in a few centimetres, so at the default
        zoom every dot of a fist lands on the wrist's dot and the hand becomes
        an unpickable blob.  Those dots are dropped until the view is zoomed in
        far enough for them to be separate.
        """
        scale, _off, _side = self._layout()
        rig = self.owner.rig
        hidden = set()
        if rig is None:
            return hidden
        for name, (sx, sy, _depth) in self._screens.items():
            if not posemod.finger_of(name):
                continue
            parents = rig.joint_ancestors(name, 1)
            if not parents:
                continue
            parent = self._screens.get(parents[0])
            if parent is None:
                continue
            gap = ((parent[0] - sx) ** 2 + (parent[1] - sy) ** 2) ** 0.5 * scale
            if gap < 8.0:
                hidden.add(name)
        return hidden

    def _handle_at(self, pos):
        scale, off, side = self._layout()
        best = None
        best_key = None
        hidden = self._crowded_fingers()
        for name, (sx, sy, depth) in self._screens.items():
            if name in hidden:
                continue
            wx = off[0] + sx * scale
            wy = off[1] + sy * scale
            d = ((wx - pos.x()) ** 2 + (wy - pos.y()) ** 2) ** 0.5
            if d > HANDLE_RADIUS:
                continue
            # nearest dot wins; on near-ties the joint facing the camera wins,
            # so an overlapped hand does not steal the elbow's dot
            key = (round(d / 3.0), d + depth * 2.0)
            if best_key is None or key < best_key:
                best, best_key = name, key
        return best

    # ------------------------------------------------------------------
    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(34, 35, 39))
        if self._pixmap is None:
            painter.setPen(QtGui.QColor(140, 140, 150))
            painter.drawText(self.rect(), AlignCenter,
                             "Load a rigged .glb to start")
            painter.end()
            return

        scale, off, side = self._layout()
        self._scale, self._off = scale, off
        painter.setRenderHint(SmoothPixmap, True)
        target = QtCore.QRectF(off[0], off[1], side, side)
        source = QtCore.QRectF(0, 0, self._size, self._size)
        painter.drawPixmap(target, self._pixmap, source)

        # grab handles
        painter.setRenderHint(Antialiasing, True)
        current = self.owner.current_joint
        locked = self.owner.locked
        hidden = self._crowded_fingers()
        for name, (sx, sy, _depth) in self._screens.items():
            if name in hidden and name != current:
                continue
            wx = off[0] + sx * scale
            wy = off[1] + sy * scale
            if name == current:
                fill = QtGui.QColor(255, 205, 70)
            elif name in locked:
                fill = QtGui.QColor(120, 220, 255)
            else:
                fill = QtGui.QColor(246, 246, 248)
            painter.setBrush(QtGui.QBrush(fill))
            painter.setPen(QtGui.QPen(QtGui.QColor(20, 20, 24, 200), 1))
            if name in locked:
                painter.drawRect(QtCore.QRectF(wx - 4, wy - 4, 8, 8))
            else:
                painter.drawEllipse(QtCore.QPointF(wx, wy), 4.5, 4.5)
        painter.end()

    # ------------------------------------------------------------------
    def mousePressEvent(self, event):
        if self._pixmap is None:
            return
        if event.button() == LeftButton:
            name = self._handle_at(event.pos())
            if name:
                self._mode = "pose"
                self.setCursor(ClosedHandCursor)
                self.owner.begin_drag(name)
                return
            self._mode = "orbit"
            self._last = event.pos()
            self.setCursor(ClosedHandCursor)
        elif event.button() in (MiddleButton, RightButton):
            self._mode = "pan"
            self._last = event.pos()
            self.setCursor(ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._mode is None:
            name = self._handle_at(event.pos()) if self._pixmap is not None else None
            if name:
                self.setCursor(OpenHandCursor)
                self.setToolTip(name)
            else:
                self.setCursor(ArrowCursor)
                self.setToolTip("")
            return
        if self._mode == "pose":
            self.owner.drag_to(*self._to_image(event.pos()))
            return
        if self._last is None:
            return
        dx = event.pos().x() - self._last.x()
        dy = event.pos().y() - self._last.y()
        self._last = event.pos()
        if self._mode == "orbit":
            self.owner.orbit(dx * 0.45, -dy * 0.45)
        elif self._mode == "pan":
            self.owner.pan(dx, dy)

    def mouseReleaseEvent(self, _event):
        if self._mode == "pose":
            self.owner.end_drag()
        self._mode = None
        self._last = None
        self.setCursor(ArrowCursor)

    def wheelEvent(self, event):
        if self._pixmap is None:
            return
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.owner.zoom_by(1.12 ** steps)

    def doubleClickEvent(self, _event):
        self.owner.reset_view()


class PoseDocker(DockWidget):
    """CSP-style 3D figure reference for Krita."""

    def __init__(self):
        super(PoseDocker, self).__init__()
        self.setWindowTitle("3D Figure Pose")
        self.model = None
        self.rig = None
        self.pose = {}
        self.props = {"height": 1.0, "heads": 0.0}
        self.locked = set()
        self.current_joint = None

        self.yaw, self.pitch = 30.0, 6.0
        self.zoom, self.lens = 1.0, render.DEFAULT_LENS_MM
        self.pan_world = (0.0, 0.0, 0.0)
        self.ik_bones = 2
        self.ik_clamp = True

        self._screens = {}
        self._frame_size = PREVIEW
        self._drag_size = DRAG_PREVIEW
        self._settle_size = PREVIEW
        self._settle_tris = SETTLE_TRIS
        self._last_render = 0.0
        self._last_sync = 0.0
        self._dragging = False
        self._plane_point = None
        self._plane_normal = (0.0, 0.0, -1.0)
        self._timer = None
        self._undo = []
        self._loading_ui = False

        self.store = presets.PresetStore()

        root = QtWidgets.QWidget()
        self.setWidget(root)
        outer = QtWidgets.QVBoxLayout(root)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)

        # ---------------- figure picker ----------------
        figure_row = QtWidgets.QHBoxLayout()
        figure_row.setSpacing(4)
        figure_row.addWidget(QtWidgets.QLabel("Figure"))
        self.figure_box = QtWidgets.QComboBox()
        self.figure_box.setToolTip("Bundled figures and the ones you opened last")
        self.figure_box.setMinimumWidth(150)
        self._figures = []
        self.figure_box.activated.connect(self._on_figure_chosen)
        figure_row.addWidget(self.figure_box, 1)
        outer.addLayout(figure_row)

        # ---------------- toolbar ----------------
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(4)
        self.load_btn = QtWidgets.QPushButton("Load .glb")
        self.load_btn.setToolTip("Load a rigged .glb figure")
        self.load_btn.clicked.connect(self.load_file)
        self.save_btn = QtWidgets.QPushButton("Save pose")
        self.save_btn.clicked.connect(self.save_pose)
        self.loadpose_btn = QtWidgets.QPushButton("Load pose")
        self.loadpose_btn.clicked.connect(self.open_pose)
        self.undo_btn = QtWidgets.QPushButton("Undo")
        self.undo_btn.clicked.connect(self.undo)
        for b in (self.load_btn, self.save_btn, self.loadpose_btn,
                  self.undo_btn):
            bar.addWidget(b)
        outer.addLayout(bar)

        # ---------------- viewport ----------------
        self.viewport = Viewport(self)
        outer.addWidget(self.viewport, 1)

        self._loading_ui = True
        # ---------------- tabs ----------------
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_pose_tab(), "Pose")
        self.tabs.addTab(self._build_hands_tab(), "Hands")
        self.tabs.addTab(self._build_camera_tab(), "Camera")
        self.tabs.addTab(self._build_body_tab(), "Body")
        self.tabs.addTab(self._build_canvas_tab(), "Canvas")
        outer.addWidget(self.tabs)
        self._loading_ui = False

        self.status = QtWidgets.QLabel("Load a rigged .glb, or press Sample.")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)

        self._refresh_figures()
        self._update_enabled()
        self._install_shortcuts()
        QtCore.QTimer.singleShot(0, self._autoload)

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------
    def _slider_row(self, grid, row, label, lo, hi, value, callback, suffix=""):
        name = QtWidgets.QLabel(label)
        slider = QtWidgets.QSlider(Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(value)
        readout = QtWidgets.QLabel(str(value) + suffix)
        readout.setMinimumWidth(38)
        readout.setAlignment(AlignRight)

        def on_change(_v, s=slider, r=readout, sfx=suffix, cb=callback):
            r.setText(str(s.value()) + sfx)
            if not self._loading_ui:
                cb(s.value())

        slider.valueChanged.connect(on_change)
        grid.addWidget(name, row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(readout, row, 2)
        return slider

    def _build_pose_tab(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(5)

        self.joint_tree = QtWidgets.QTreeWidget()
        self.joint_tree.setHeaderLabels(["Joint", "Locked"])
        self.joint_tree.setRootIsDecorated(True)
        self.joint_tree.setMaximumHeight(150)
        self.joint_tree.itemSelectionChanged.connect(self._on_joint_selected)
        layout.addWidget(self.joint_tree)

        box = QtWidgets.QGroupBox("Rotation (degrees)")
        grid = QtWidgets.QGridLayout(box)
        self.axis_sliders = []
        for row, axis in enumerate("XYZ"):
            s = self._slider_row(grid, row, axis, -180, 180, 0,
                                 lambda _v, r=row: self._on_axis_slider(r),
                                 u"\u00b0")
            self.axis_sliders.append(s)
        layout.addWidget(box)

        row = QtWidgets.QHBoxLayout()
        self.lock_box = QtWidgets.QCheckBox("Lock joint (pivot)")
        self.lock_box.setToolTip("A locked joint never rotates when you drag "
                                 "another one: it becomes the pivot")
        self.lock_box.toggled.connect(self._on_lock_toggled)
        row.addWidget(self.lock_box)
        layout.addLayout(row)

        row2 = QtWidgets.QHBoxLayout()
        self.reset_joint_btn = QtWidgets.QPushButton("Reset joint")
        self.reset_joint_btn.clicked.connect(self.reset_joint)
        self.reset_pose_btn = QtWidgets.QPushButton("Reset pose")
        self.reset_pose_btn.clicked.connect(self.reset_pose)
        self.mirror_btn = QtWidgets.QPushButton("Mirror L<->R")
        self.mirror_btn.clicked.connect(self.mirror_pose)
        for b in (self.reset_joint_btn, self.reset_pose_btn, self.mirror_btn):
            row2.addWidget(b)
        layout.addLayout(row2)

        row3 = QtWidgets.QHBoxLayout()
        row3.addWidget(QtWidgets.QLabel("Drag bends"))
        self.ik_spin = QtWidgets.QSpinBox()
        self.ik_spin.setRange(1, 4)
        self.ik_spin.setValue(self.ik_bones)
        self.ik_spin.setToolTip("How many bones above a dragged joint may "
                                "rotate (2 is the natural arm/leg feel)")
        self.ik_spin.valueChanged.connect(self._on_ik_bones)
        row3.addWidget(self.ik_spin)
        self.clamp_box = QtWidgets.QCheckBox("Limits")
        self.clamp_box.setChecked(True)
        self.clamp_box.setToolTip("Clamp joints to anatomical-ish ranges")
        self.clamp_box.toggled.connect(self._on_clamp)
        row3.addWidget(self.clamp_box)
        row3.addStretch(1)
        layout.addLayout(row3)
        layout.addStretch(1)
        return page

    def _build_hands_tab(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        info = QtWidgets.QLabel("Grip presets pose every finger of the rig. "
                                "Rigs without finger bones only curl the wrist.")
        info.setWordWrap(True)
        layout.addWidget(info)

        grid = QtWidgets.QGridLayout()
        self.grip_btns = []
        for i, name in enumerate(GRIP_NAMES):
            b = QtWidgets.QPushButton(name)
            b.clicked.connect(lambda _=False, g=name: self.apply_grip(g))
            grid.addWidget(b, i // 3, i % 3)
            self.grip_btns.append(b)
        layout.addLayout(grid)

        body = QtWidgets.QGridLayout()
        self.curl_slider = self._slider_row(body, 0, "Curl", 0, 100, 0,
                                            self._on_curl, "%")
        layout.addLayout(body)

        row = QtWidgets.QHBoxLayout()
        self.hand_side = QtWidgets.QComboBox()
        self.hand_side.addItems(["Both hands", "Left", "Right"])
        row.addWidget(self.hand_side)
        self.release_btn = QtWidgets.QPushButton("Open hands")
        self.release_btn.clicked.connect(lambda: self.apply_grip("Open"))
        row.addWidget(self.release_btn)
        layout.addLayout(row)
        layout.addStretch(1)
        return page

    def _build_camera_tab(self):
        page = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(page)
        self.yaw_slider = self._slider_row(grid, 0, "Yaw", -180, 180,
                                           int(self.yaw), self._on_camera, u"\u00b0")
        self.pitch_slider = self._slider_row(grid, 1, "Pitch", -89, 89,
                                             int(self.pitch), self._on_camera, u"\u00b0")
        self.zoom_slider = self._slider_row(grid, 2, "Zoom", 25, 400, 100,
                                            self._on_camera, "%")
        self.fov_slider = self._slider_row(grid, 3, "Lens", 12, 200,
                                           int(round(self.lens)),
                                           self._on_camera, "mm")
        self.fov_slider.setToolTip(
            "Focal length. FOV = 2 x arctan(d / 2f) with d = 36 mm (full frame):\n"
            "12 mm is a wide angle, 50 mm the reference lens, 200 mm a long "
            "lens that flattens perspective.")
        self.fov_label = QtWidgets.QLabel("")
        self.fov_label.setWordWrap(True)
        grid.addWidget(self.fov_label, 4, 0, 1, 3)
        btn = QtWidgets.QPushButton("Reset view")
        btn.clicked.connect(self.reset_view)
        grid.addWidget(btn, 5, 0, 1, 3)
        grid.setRowStretch(6, 1)
        self._update_fov_label()
        return page

    def _build_body_tab(self):
        page = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(page)
        self.height_slider = self._slider_row(grid, 0, "Height", 70, 140, 100,
                                              self._on_body, "%")
        self.heads_slider = self._slider_row(grid, 1, "Heads tall", 40, 100, 70,
                                             self._on_body, "")
        hint = QtWidgets.QLabel("Height scales the whole figure; heads tall "
                                "stretches the legs and torso for a different "
                                "head-to-body ratio.")
        hint.setWordWrap(True)
        grid.addWidget(hint, 2, 0, 1, 3)
        btn = QtWidgets.QPushButton("Reset body")
        btn.clicked.connect(self.reset_body)
        grid.addWidget(btn, 3, 0, 1, 3)
        grid.setRowStretch(4, 1)
        return page

    def _build_canvas_tab(self):
        page = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(page)

        grid.addWidget(QtWidgets.QLabel("Size (px)"), 0, 0)
        self.size_spin = QtWidgets.QSpinBox()
        self.size_spin.setRange(256, 4096)
        self.size_spin.setSingleStep(128)
        self.size_spin.setValue(1024)
        grid.addWidget(self.size_spin, 0, 1)

        grid.addWidget(QtWidgets.QLabel("Style"), 1, 0)
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(["Shaded", "Silhouette"])
        self.mode_combo.currentIndexChanged.connect(lambda _i: self._schedule())
        grid.addWidget(self.mode_combo, 1, 1)

        grid.addWidget(QtWidgets.QLabel("Layer"), 2, 0)
        self.layer_name = QtWidgets.QLineEdit("Figure reference")
        grid.addWidget(self.layer_name, 2, 1)

        self.send_btn = QtWidgets.QPushButton("Send to layer")
        self.send_btn.setToolTip("Replaces the named layer, or adds it")
        self.send_btn.clicked.connect(self.export_layer)
        grid.addWidget(self.send_btn, 3, 0, 1, 2)

        self.newdoc_btn = QtWidgets.QPushButton("New document + send")
        self.newdoc_btn.clicked.connect(self.export_new_document)
        grid.addWidget(self.newdoc_btn, 4, 0, 1, 2)

        hint = QtWidgets.QLabel("The reference lands on its own layer, centred. "
                                "Paint on a layer above it.")
        hint.setWordWrap(True)
        grid.addWidget(hint, 5, 0, 1, 2)
        grid.setRowStretch(6, 1)
        return page

    def _install_shortcuts(self):
        try:
            self._undo_shortcut = QtGui.QShortcut(
                QtGui.QKeySequence("Ctrl+Z"), self.viewport)
            self._undo_shortcut.activated.connect(self.undo)
        except Exception:
            self._undo_shortcut = None

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------
    def _autoload(self):
        path = self.store.last_model()
        if path and os.path.exists(path):
            self.load_model(path, quiet=True)
            return
        sample = sample_model_path()
        if sample:
            self.load_model(sample, quiet=True)

    def load_sample(self):
        path = sample_model_path()
        if not path:
            self._say("No bundled .glb next to the plugin; use Load .glb.")
            return
        self.load_model(path)

    def _on_figure_chosen(self, index):
        if 0 <= index < len(self._figures):
            path = self._figures[index][1]
            if os.path.abspath(path) == os.path.abspath(self.store.last_model() or ""):
                self._say("%s is already loaded." % self.figure_box.currentText())
                return
            self.load_model(path)

    def _refresh_figures(self):
        """Rebuild the picker from the bundled figures plus the recent files."""
        self._figures = figure_choices(self.store)
        blocked = self.figure_box.blockSignals(True)
        self.figure_box.clear()
        for label, _path in self._figures:
            self.figure_box.addItem(label)
        self.figure_box.setEnabled(bool(self._figures))
        self.figure_box.blockSignals(blocked)
        if self._figures:
            self._sync_figure_box(self.store.last_model())
        else:
            self.figure_box.setCurrentIndex(-1)

    def _sync_figure_box(self, path):
        """Show the loaded figure in the picker, or nothing for an unknown one."""
        try:
            target = os.path.abspath(path or "")
        except Exception:
            return
        for i, (_label, choice) in enumerate(self._figures):
            if os.path.abspath(choice) == target:
                if self.figure_box.currentIndex() != i:
                    self.figure_box.setCurrentIndex(i)
                return
        # a file the picker does not know: leave nothing selected than mislead
        if path:
            self.figure_box.setCurrentIndex(-1)

    def load_file(self):
        start = ""
        last = self.store.last_model()
        if last and os.path.dirname(last):
            start = os.path.dirname(last)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            None, "Open rigged figure", start,
            "glTF model (*.glb *.gltf);;All files (*)")
        if path:
            self.load_model(path)

    def load_model(self, path, quiet=False):
        try:
            model = glb.load(path)
            rig = posemod.Rig(model)
        except Exception as exc:
            if not quiet:
                QtWidgets.QMessageBox.warning(None, "Could not load",
                                              "%s\n\n%s" % (path, exc))
            self._say("Could not load %s" % os.path.basename(path))
            return
        self.model, self.rig = model, rig
        self.pose = {}
        self.locked = set()
        self.current_joint = None
        self.props = {"height": 1.0, "heads": 0.0}
        self.pan_world = (0.0, 0.0, 0.0)
        self.store.set_last_model(path)
        self.store.add_recent(path)
        self._refresh_figures()
        self._rebuild_joint_tree()
        self._sync_sliders()
        self._loading_ui = True
        self.heads_slider.setValue(int(round(max(4.0, min(10.0, rig.base_heads)) * 10)))
        self._loading_ui = False
        self._update_enabled()
        # build the preview levels now: neither the first drag nor the settled
        # frame should pay for decimating a dense mesh mid-gesture
        if len(rig.model["meshes"]) and sum(len(m["idx"]) for m in rig.model["meshes"]) > DRAG_TRIS:
            self._say("Preparing preview...")
            QtWidgets.QApplication.instance().processEvents()
            rig.preview_rig(DRAG_TRIS)
            rig.preview_rig(self._settle_tris)
        self.reset_view()
        fingers = len(rig.finger_names)
        self._say("%s - %d joints, %d finger bones, %.1f heads tall"
                  % (os.path.basename(path), len(rig.joint_names), fingers,
                     rig.base_heads))

    def _rebuild_joint_tree(self):
        self.joint_tree.clear()
        if not self.rig:
            return
        groups = {}
        for name in self.rig.joint_names:
            groups.setdefault(posemod.joint_group(name), []).append(name)
        for group in posemod.GROUP_ORDER:
            names = groups.get(group)
            if not names:
                continue
            top = QtWidgets.QTreeWidgetItem([group, ""])
            try:
                top.setFlags(top.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            except Exception:
                try:
                    top.setFlags(top.flags() & ~Qt.ItemIsSelectable)
                except Exception:
                    pass
            self.joint_tree.addTopLevelItem(top)
            for name in sorted(names):
                child = QtWidgets.QTreeWidgetItem([name, ""])
                child.setData(0, UserRole, name)
                top.addChild(child)
        self.joint_tree.expandAll()

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------
    def _view(self, size):
        if not self.rig:
            return None
        center, radius = self.rig.frame(self.props)
        center = linalg.add(center, self.pan_world)
        lo, hi = self.rig.frame_bounds(self.props)
        pan = self.pan_world
        box = ((lo[0] + pan[0], lo[1] + pan[1], lo[2] + pan[2]),
               (hi[0] + pan[0], hi[1] + pan[1], hi[2] + pan[2]))
        return render.View(center, radius, self.yaw, self.pitch, self.zoom,
                           self.lens, box=box)

    def mode(self):
        return "silhouette" if self.mode_combo.currentIndex() == 1 else "shaded"

    def _schedule(self):
        if self._timer is None:
            self._timer = QtCore.QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.timeout.connect(self._render)
        self._timer.start(16)

    def _render(self):
        if not self.rig:
            return
        size = int(self._drag_size if self._dragging else self._settle_size)
        min_area = DRAG_MIN_AREA if self._dragging else 0.0
        # a dense rig is previewed through a decimated copy; the export uses the
        # full mesh.  Building that copy is a one-off, so it stays out of the
        # frame timing that drives the resolution ladder.
        preview = self.rig.preview_rig(DRAG_TRIS if self._dragging
                                       else self._settle_tris)
        started = time.time()
        try:
            view = self._view(size)
            buf, covered, screens = render.render(
                preview, self.pose, self.props, view, size,
                mode=self.mode(), min_area=min_area)
        except Exception:
            self._say("Render failed: " + traceback.format_exc(limit=2)
                      .replace("\n", " ")[:300])
            return
        self._last_render = time.time() - started
        if self._dragging:
            # keep the preview inside the frame budget by trading resolution
            if self._last_render > FRAME_BUDGET * 1.6 and self._drag_size > MIN_PREVIEW:
                self._drag_size = max(MIN_PREVIEW, int(self._drag_size * 0.75))
            elif self._last_render < FRAME_BUDGET * 0.6 and self._drag_size < DRAG_PREVIEW:
                self._drag_size = min(DRAG_PREVIEW, int(self._drag_size / 0.85))
        else:
            # a dense rig takes longer than a drag frame to finish; keep the
            # settled picture a little smaller rather than freezing the UI
            if self._last_render > 0.15 and self._settle_tris > MIN_SETTLE_TRIS:
                self._settle_tris = max(MIN_SETTLE_TRIS, int(self._settle_tris * 0.6))
            elif self._last_render < 0.06 and self._settle_tris < SETTLE_TRIS:
                self._settle_tris = min(SETTLE_TRIS, int(self._settle_tris * 1.5))
            if self._last_render > 0.12 and self._settle_size > 280:
                self._settle_size = max(280, int(self._settle_size * 0.8))
            elif self._last_render < 0.03 and self._settle_size < PREVIEW:
                self._settle_size = min(PREVIEW, int(self._settle_size / 0.9))
        self._frame_size = size
        self._screens = screens
        pixmap = QPixmap.fromImage(_bgra_to_qimage(buf, size))
        self.viewport.set_frame(pixmap, screens, size)
        self.status.setText("%d joints - %d px covered - drag a dot to pose, "
                            "drag empty space to orbit"
                            % (len(self.rig.joint_names), covered))

    def _say(self, text):
        self.status.setText(text)

    # ------------------------------------------------------------------
    # posing interaction
    # ------------------------------------------------------------------
    def begin_drag(self, name):
        if not self.rig:
            return
        if posemod.is_root_joint(name):
            self._say("%s is the root of the figure - rotate it with the X/Y/Z "
                      "sliders, or lock a joint to pivot around." % name)
            return
        self._push_undo()
        self.current_joint = name
        self._select_in_tree(name)
        self._sync_sliders()
        worlds = self.rig.joint_worlds(self.pose, self.props)
        self._plane_point = worlds.get(name, (0.0, 0.0, 0.0))
        view = self._view(self._frame_size)
        if view:
            self._plane_normal = linalg.normalize(
                linalg.sub(view.center, view.eye))
        self._dragging = True
        self._schedule()

    def drag_to(self, ix, iy):
        if not self.rig or not self.current_joint:
            return
        size = self._frame_size
        view = self._view(size)
        target = None
        if view:
            target = view.ray_to_plane(ix, iy, size, self._plane_point,
                                       self._plane_normal)
        if target is None:
            return
        touched = self.rig.solve_ik(self.pose, self.props, self.current_joint,
                                    target, max_bones=self.ik_bones,
                                    locked=self.locked)
        if touched and self.ik_clamp:
            self.rig.clamp_pose(self.pose, set(touched))
        self._schedule()
        now = time.time()
        if now - self._last_sync > 0.12:      # slider updates are not free
            self._last_sync = now
            self._sync_sliders()

    def end_drag(self):
        self._dragging = False
        self._sync_sliders()
        self._schedule()

    def orbit(self, dyaw, dpitch):
        self.yaw = (self.yaw + dyaw) % 360.0
        if self.yaw > 180:
            self.yaw -= 360
        self.pitch = max(-89.0, min(89.0, self.pitch + dpitch))
        self._loading_ui = True
        self.yaw_slider.setValue(int(round(self.yaw)))
        self.pitch_slider.setValue(int(round(self.pitch)))
        self._loading_ui = False
        self._schedule()

    def pan(self, dx, dy):
        if not self.rig:
            return
        size = self._frame_size
        view = self._view(size)
        if not view:
            return
        forward = linalg.normalize(linalg.sub(view.center, view.eye))
        right = linalg.normalize(linalg.cross(forward, (0.0, 1.0, 0.0)))
        up = linalg.cross(right, forward)
        per_px = view.world_per_pixel(size)
        shift = linalg.add(linalg.scale(right, -dx * per_px),
                           linalg.scale(up, dy * per_px))
        self.pan_world = linalg.add(self.pan_world, shift)
        self._schedule()

    def zoom_by(self, factor):
        self.zoom = max(0.25, min(4.0, self.zoom * factor))
        self._loading_ui = True
        self.zoom_slider.setValue(int(round(self.zoom * 100)))
        self._loading_ui = False
        self._schedule()

    def reset_view(self):
        self.yaw, self.pitch = 30.0, 6.0
        self.zoom = 1.0
        self.lens = render.DEFAULT_LENS_MM
        self.pan_world = (0.0, 0.0, 0.0)
        self._loading_ui = True
        self.yaw_slider.setValue(30)
        self.pitch_slider.setValue(6)
        self.zoom_slider.setValue(100)
        self.fov_slider.setValue(int(round(self.lens)))
        self._loading_ui = False
        self._update_fov_label()
        self._schedule()

    # ------------------------------------------------------------------
    # joint / slider plumbing
    # ------------------------------------------------------------------
    def _select_in_tree(self, name):
        for i in range(self.joint_tree.topLevelItemCount()):
            top = self.joint_tree.topLevelItem(i)
            for j in range(top.childCount()):
                child = top.child(j)
                if child.data(0, UserRole) == name:
                    self._loading_ui = True
                    self.joint_tree.setCurrentItem(child)
                    self._loading_ui = False
                    return

    def _on_joint_selected(self):
        if self._loading_ui:
            return
        item = self.joint_tree.currentItem()
        name = item.data(0, UserRole) if item is not None else None
        if not name:
            return
        self.current_joint = name
        self._sync_sliders()
        self.viewport.update()

    def _sync_sliders(self):
        name = self.current_joint
        if not self.rig or not name:
            return
        rx, ry, rz = self.rig.euler_of(self.pose, name)
        self._loading_ui = True
        for slider, value in zip(self.axis_sliders, (rx, ry, rz)):
            slider.setValue(int(round(max(-180, min(180, value)))))
        self.lock_box.setChecked(name in self.locked)
        self._loading_ui = False

    def _on_axis_slider(self, _index):
        if not self.rig or not self.current_joint or self._loading_ui:
            return
        rx, ry, rz = [s.value() for s in self.axis_sliders]
        value = linalg.euler_xyz_to_mat3(rx, ry, rz)
        if self.ik_clamp:
            value = self.rig.clamp_rotation(self.current_joint, value)
        if _is_identity(value):
            self.pose.pop(self.current_joint, None)
        else:
            self.pose[self.current_joint] = value
        self._sync_sliders()          # show where the limit stopped us
        self._schedule()
        self.viewport.update()

    def _on_lock_toggled(self, on):
        if self._loading_ui or not self.current_joint:
            return
        if on:
            self.locked.add(self.current_joint)
        else:
            self.locked.discard(self.current_joint)
        self._update_tree_locks()
        self.viewport.update()

    def _update_tree_locks(self):
        for i in range(self.joint_tree.topLevelItemCount()):
            top = self.joint_tree.topLevelItem(i)
            for j in range(top.childCount()):
                child = top.child(j)
                name = child.data(0, UserRole)
                child.setText(1, "lock" if name in self.locked else "")

    def _on_ik_bones(self, value):
        self.ik_bones = int(value)

    def _on_clamp(self, on):
        self.ik_clamp = bool(on)

    def reset_joint(self):
        if not self.current_joint:
            return
        self._push_undo()
        self.pose.pop(self.current_joint, None)
        self._sync_sliders()
        self._schedule()

    def reset_pose(self):
        if not self.rig:
            return
        self._push_undo()
        self.pose = {}
        self._sync_sliders()
        self._schedule()

    def mirror_pose(self):
        if not self.rig:
            return
        self._push_undo()
        self.pose = self.rig.mirror_pose(self.pose)
        self._sync_sliders()
        self._schedule()

    # ------------------------------------------------------------------
    # hands
    # ------------------------------------------------------------------
    def _hand_side(self):
        index = self.hand_side.currentIndex()
        return None if index == 0 else ("L" if index == 1 else "R")

    def apply_grip(self, grip):
        if not self.rig:
            return
        if not self.rig.has_fingers():
            self._say("This rig has no finger bones - grip presets need a rig "
                      "with fingers (see tools/rig_fingers.py).")
            return
        self._push_undo()
        side = self._hand_side()
        names = self.rig.apply_grip(self.pose, grip, 1.0, side)
        self._loading_ui = True
        self.curl_slider.setValue(0)
        self._loading_ui = False
        self._sync_sliders()
        self._schedule()
        self._say("%s grip applied to %d bones" % (grip, len(names)))

    def _on_curl(self, value):
        if not self.rig or not self.rig.has_fingers():
            return
        side = self._hand_side()
        for name in list(self.pose.keys()):
            info = posemod.finger_of(name)
            if info and (side is None or info[0] == side):
                self.pose.pop(name, None)
        self.rig.apply_grip(self.pose, "Fist", float(value) / 100.0, side)
        self._schedule()

    # ------------------------------------------------------------------
    # camera / body
    # ------------------------------------------------------------------
    def _on_camera(self, _value):
        self.yaw = float(self.yaw_slider.value())
        self.pitch = float(self.pitch_slider.value())
        self.zoom = max(0.25, self.zoom_slider.value() / 100.0)
        self.lens = float(self.fov_slider.value())
        self._update_fov_label()
        self._schedule()

    def _update_fov_label(self):
        if getattr(self, "fov_label", None) is None:
            return
        fov = math.degrees(render.lens_fov(self.lens, render.SENSOR_MM))
        self.fov_label.setText(
            "%d mm lens on a 36 mm sensor: %.1f\u00b0 across the frame"
            % (int(round(self.lens)), fov))

    def _on_body(self, _value):
        self.props = {"height": self.height_slider.value() / 100.0,
                      "heads": self.heads_slider.value() / 10.0}
        self._schedule()

    def reset_body(self):
        self.props = {"height": 1.0, "heads": 0.0}
        if self.rig:
            self.heads_slider.setValue(
                int(round(max(4.0, min(10.0, self.rig.base_heads)) * 10)))
        self._loading_ui = True
        self.height_slider.setValue(100)
        self._loading_ui = False
        self._schedule()

    # ------------------------------------------------------------------
    # presets
    # ------------------------------------------------------------------
    def _camera_dict(self):
        return {"yaw": self.yaw, "pitch": self.pitch, "zoom": self.zoom,
                "lens": self.lens,
                "fov": math.degrees(render.lens_fov(self.lens, render.SENSOR_MM)),
                "pan": list(self.pan_world)}

    def save_pose(self):
        if not self.rig:
            return
        name, ok = QtWidgets.QInputDialog.getText(None, "Save pose",
                                                  "Pose name:", text="Pose")
        if not ok or not name.strip():
            return
        payload = {"pose": posemod.pose_to_json(self.pose),
                   "camera": self._camera_dict(),
                   "body": dict(self.props),
                   "model": os.path.basename(self.store.last_model() or "")}
        if self.store.put(name.strip(), payload):
            self._say('Saved pose "%s"' % name.strip())
        else:
            self._say("Could not write %s" % self.store.path)

    def open_pose(self):
        if not self.rig:
            return
        names = self.store.names()
        if not names:
            self._say("No saved poses yet - pose the figure and press Save pose.")
            return
        name, ok = QtWidgets.QInputDialog.getItem(None, "Load pose", "Pose:",
                                                  names, 0, False)
        if not ok or not name:
            return
        self.apply_preset(name)

    def apply_preset(self, name):
        payload = self.store.get(name)
        if not payload:
            return
        self._push_undo()
        self.pose = posemod.pose_from_json(payload.get("pose"))
        body = payload.get("body") or {}
        self.props = {"height": float(body.get("height", 1.0)),
                      "heads": float(body.get("heads", 0.0))}
        cam = payload.get("camera") or {}
        self.yaw = float(cam.get("yaw", self.yaw))
        self.pitch = float(cam.get("pitch", self.pitch))
        self.zoom = max(0.25, min(4.0, float(cam.get("zoom", self.zoom))))
        if "lens" in cam:
            self.lens = max(1.0, float(cam["lens"]))
        elif "fov" in cam:            # older presets stored the field of view
            self.lens = render.SENSOR_MM / (2.0 * math.tan(
                math.radians(float(cam["fov"])) * 0.5))
        pan = cam.get("pan") or [0.0, 0.0, 0.0]
        self.pan_world = tuple(float(v) for v in pan)
        self._loading_ui = True
        self.yaw_slider.setValue(int(round(self.yaw)))
        self.pitch_slider.setValue(int(round(self.pitch)))
        self.zoom_slider.setValue(int(round(self.zoom * 100)))
        self.fov_slider.setValue(int(round(min(200.0, max(12.0, self.lens)))))
        self.lens = float(self.fov_slider.value())
        self.height_slider.setValue(int(round(self.props["height"] * 100)))
        if self.props["heads"] > 0:
            self.heads_slider.setValue(int(round(self.props["heads"] * 10)))
        self._loading_ui = False
        self._update_fov_label()
        self._sync_sliders()
        self._schedule()
        self._say('Loaded pose "%s"' % name)

    # ------------------------------------------------------------------
    # undo
    # ------------------------------------------------------------------
    def _push_undo(self):
        self._undo.append((dict(self.pose), dict(self.props)))
        if len(self._undo) > 40:
            self._undo.pop(0)

    def undo(self):
        if not self._undo:
            self._say("Nothing to undo")
            return
        pose, props = self._undo.pop()
        self.pose = pose
        self.props = props
        self._loading_ui = True
        self.height_slider.setValue(int(round(props.get("height", 1.0) * 100)))
        if props.get("heads", 0.0) > 0:
            self.heads_slider.setValue(int(round(props["heads"] * 10)))
        self._loading_ui = False
        self._sync_sliders()
        self._schedule()

    # ------------------------------------------------------------------
    # export to Krita
    # ------------------------------------------------------------------
    def _render_pixels(self, size):
        view = self._view(size)
        buf, covered, _screens = render.render(self.rig, self.pose, self.props,
                                               view, size, mode=self.mode())
        return buf, covered

    def _doc_depth(self, doc):
        try:
            cs = doc.colorSpace()
            model = cs.model()
            depth = cs.depth()
            return model, depth
        except Exception:
            pass
        try:
            return doc.colorModel(), doc.colorDepth()
        except Exception:
            return "RGBA", "U8"

    def _pixel_bytes(self, buf, size, depth):
        """8-bit premultiplied BGRA -> the document's channel depth."""
        if depth == "U8":
            return bytes(buf)
        if depth == "U16":
            data = bytearray(size * size * 8)
            i = 0
            for v in buf:
                value = int(v) * 257
                data[i] = value & 0xFF
                data[i + 1] = (value >> 8) & 0xFF
                i += 2
            return bytes(data)
        if depth in ("F16", "F32"):
            import struct
            code = "e" if depth == "F16" else "f"
            out = bytearray()
            pack = struct.Struct("<" + code).pack
            for i in range(0, len(buf), 4):
                b, g, r, a = buf[i], buf[i + 1], buf[i + 2], buf[i + 3]
                out += pack(b / 255.0) + pack(g / 255.0) + \
                    pack(r / 255.0) + pack(a / 255.0)
            return bytes(out)
        return bytes(buf)                                   # best effort

    def _get_or_make_layer(self, doc, name):
        try:
            existing = doc.rootNode().findChildNodes(name, False, False)
        except Exception:
            existing = []
        if existing:
            return existing[0], False
        node = doc.createNode(name, "paintlayer")
        if node is None:
            return None, True
        root = doc.rootNode()
        add = getattr(root, "addChildNode", None) or getattr(root, "addChild", None)
        if add is not None:
            add(node, None)
        return node, True

    def export_layer(self):
        if not self.rig:
            self._say("Load a figure first.")
            return
        doc = Krita.instance().activeDocument()
        if doc is None:
            self.export_new_document()
            return
        model, depth = self._doc_depth(doc)
        if model != "RGBA":
            QtWidgets.QMessageBox.information(
                None, "Unsupported image",
                "The reference layer needs an RGBA (RGB + alpha) image. This "
                "document is %s.\n\nConvert it, or use New document + send."
                % (model or "unknown"))
            return

        size = int(self.size_spin.value())
        self._say("Rendering %d px..." % size)
        QtWidgets.QApplication.instance().processEvents()
        buf, covered = self._render_pixels(size)
        if covered <= 0:
            self._say("Nothing to send: the figure is off screen.")
            return
        name = self.layer_name.text().strip() or "Figure reference"
        node, _created = self._get_or_make_layer(doc, name)
        if node is None:
            self._say("Krita refused to create the layer.")
            return
        x = max(0, (doc.width() - size) // 2)
        y = max(0, (doc.height() - size) // 2)
        data = self._pixel_bytes(buf, size, depth)
        ok = node.setPixelData(data, x, y, size, size)
        doc.refreshProjection()
        if ok:
            self._say('Sent %d px to layer "%s" (%s).' % (size, name, depth))
        else:
            self._say("setPixelData failed - try an 8-bit RGBA document.")

    def export_new_document(self):
        if not self.rig:
            self._say("Load a figure first.")
            return
        size = int(self.size_spin.value())
        app = Krita.instance()
        doc = app.createDocument(size, size, "Figure reference", "RGBA", "U8",
                                 "", 300.0)
        if doc is None:
            self._say("Could not create a document.")
            return
        win = app.activeWindow()
        if win is not None:
            win.addView(doc)
        self.export_layer()

    # ------------------------------------------------------------------
    def _update_enabled(self):
        has = self.rig is not None
        for w in (self.save_btn, self.loadpose_btn, self.mirror_btn,
                  self.reset_pose_btn, self.send_btn, self.newdoc_btn,
                  self.joint_tree, self.viewport):
            w.setEnabled(True)
        for w in (self.reset_joint_btn, *self.axis_sliders, self.lock_box,
                  self.ik_spin, self.clamp_box, self.curl_slider,
                  self.hand_side, self.release_btn, *self.grip_btns,
                  self.height_slider, self.heads_slider):
            w.setEnabled(has)
        if not has:
            self.viewport.clear()

    # required by Krita
    def canvasChanged(self, canvas):
        pass
