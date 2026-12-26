import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QSlider,
    QListWidget, QFileDialog, QMessageBox, QGroupBox,
)
from krita import DockWidget, Krita

from .glb import load_glb
from .render import render_pose, to_premultiplied_bgra8, model_bounds

PREVIEW = 320


class Viewer(QLabel):
    """Drag to orbit, wheel to zoom. Calls back on change."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setMinimumSize(PREVIEW, PREVIEW)
        self.setAlignment(Qt.AlignCenter)
        self._last = None

    def mousePressEvent(self, e):
        self._last = e.pos()

    def mouseMoveEvent(self, e):
        if self._last is None:
            return
        d = e.pos() - self._last
        self._last = e.pos()
        self.owner.orbit(d.x() * 0.5, d.y() * 0.5)

    def mouseReleaseEvent(self, _):
        self._last = None

    def wheelEvent(self, e):
        step = 1.1 if e.angleDelta().y() > 0 else 1 / 1.1
        self.owner.zoom_by(step)


class PoseDocker(DockWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Figure Pose Reference")
        self.model = None
        self.pose = {}                 # joint name -> [rx, ry, rz] degrees
        self.yaw, self.pitch, self.zoom = 30.0, 10.0, 1.0
        self.center, self.radius = np.zeros(3), 1.0
        self.current_joint = None

        root = QWidget()
        self.setWidget(root)
        layout = QVBoxLayout(root)

        row = QHBoxLayout()
        self.load_btn = QPushButton("Load .glb")
        self.load_btn.clicked.connect(self.load_file)
        self.reset_pose_btn = QPushButton("Reset pose")
        self.reset_pose_btn.clicked.connect(self.reset_pose)
        self.reset_cam_btn = QPushButton("Reset view")
        self.reset_cam_btn.clicked.connect(self.reset_view)
        for b in (self.load_btn, self.reset_pose_btn, self.reset_cam_btn):
            row.addWidget(b)
        layout.addLayout(row)

        self.viewer = Viewer(self)
        layout.addWidget(self.viewer, 1)

        self.joint_list = QListWidget()
        self.joint_list.setMaximumHeight(110)
        self.joint_list.currentTextChanged.connect(self.select_joint)
        layout.addWidget(self.joint_list)

        self.axis_sliders = []
        box = QGroupBox("Joint rotation (degrees)")
        vb = QVBoxLayout(box)
        for axis in ("X", "Y", "Z"):
            lbl = QLabel(axis)
            s = QSlider(Qt.Horizontal)
            s.setRange(-180, 180)
            s.setValue(0)
            s.valueChanged.connect(self.on_slider)
            r = QHBoxLayout()
            r.addWidget(lbl)
            r.addWidget(s)
            vb.addLayout(r)
            self.axis_sliders.append(s)
        layout.addWidget(box)

        self.export_btn = QPushButton("Export as new layer")
        self.export_btn.clicked.connect(self.export_layer)
        layout.addWidget(self.export_btn)

        self.status = QLabel("Load a rigged .glb to start.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._refresh_enabled()

    # ----- state
    def _refresh_enabled(self):
        has = self.model is not None
        for w in (self.reset_pose_btn, self.reset_cam_btn, self.export_btn,
                  self.joint_list, *self.axis_sliders):
            w.setEnabled(has)

    def load_file(self):
        path, _ = QFileDialog.getOpenFileName(None, "Open GLB", "", "GLB (*.glb)")
        if not path:
            return
        try:
            self.model = load_glb(path)
        except Exception as exc:  # show the reason instead of crashing Krita
            QMessageBox.warning(None, "Could not load", str(exc))
            return
        self.pose = {}
        self.center, self.radius = model_bounds(self.model)
        names = []
        for skin in self.model["skins"]:
            names += [n for n in skin["names"] if n not in names]
        self.joint_list.clear()
        self.joint_list.addItems(names)
        if names:
            self.joint_list.setCurrentRow(0)
        n_skins = len(self.model["skins"])
        self.status.setText(f"Loaded. {len(names)} joints in {n_skins} skin(s)."
                            if n_skins else "Loaded (no rig: static reference only).")
        self._refresh_enabled()
        self.reset_view()

    def select_joint(self, name):
        self.current_joint = name or None
        vals = self.pose.get(name, [0, 0, 0]) if name else [0, 0, 0]
        for s, v in zip(self.axis_sliders, vals):
            s.blockSignals(True)
            s.setValue(int(round(v)))
            s.blockSignals(False)

    def on_slider(self, _):
        if not self.current_joint:
            return
        self.pose[self.current_joint] = [s.value() for s in self.axis_sliders]
        self.render()

    def reset_pose(self):
        self.pose = {}
        self.select_joint(self.current_joint)
        self.render()

    def reset_view(self):
        self.yaw, self.pitch, self.zoom = 30.0, 10.0, 1.0
        self.render()

    def orbit(self, dyaw, dpitch):
        self.yaw = (self.yaw + dyaw) % 360
        self.pitch = float(np.clip(self.pitch + dpitch, -89, 89))
        self.render()

    def zoom_by(self, factor):
        self.zoom = float(np.clip(self.zoom * factor, 0.2, 5.0))
        self.render()

    # ----- rendering
    def _rgba_to_qimage(self, img, size):
        data = to_premultiplied_bgra8(img).tobytes()  # keep alive until copied
        qimg = QImage(data, size, size, size * 4, QImage.Format_ARGB32)
        return qimg.copy()

    def render(self):
        if self.model is None:
            return
        img = render_pose(self.model, self.pose, PREVIEW, self.yaw, self.pitch,
                          self.zoom, self.center, self.radius)
        self.viewer.setPixmap(QPixmap.fromImage(self._rgba_to_qimage(img, PREVIEW)))

    def export_layer(self):
        if self.model is None:
            return
        doc = Krita.instance().activeDocument()
        if doc is None:
            QMessageBox.information(None, "No document", "Open a document first.")
            return
        w, h = doc.width(), doc.height()
        size = max(w, h)
        img = render_pose(self.model, self.pose, size, self.yaw, self.pitch,
                          self.zoom, self.center, self.radius)
        # Place the square render on a canvas-sized transparent layer, centred.
        canvas = np.zeros((h, w, 4), np.uint8)
        bgra = to_premultiplied_bgra8(img)
        x0, y0 = (w - size) // 2, (h - size) // 2
        canvas_y0, canvas_x0 = max(y0, 0), max(x0, 0)
        src_y0, src_x0 = max(-y0, 0), max(-x0, 0)
        hh = min(h, size) ; ww = min(w, size)
        canvas[canvas_y0:canvas_y0 + hh, canvas_x0:canvas_x0 + ww] = \
            bgra[src_y0:src_y0 + hh, src_x0:src_x0 + ww]
        node = doc.createNode("Figure reference", "paintlayer")
        doc.rootNode().addChild(node, None)
        node.setPixelData(canvas.tobytes(), 0, 0, w, h)
        doc.refreshProjection()
        self.status.setText("Exported a reference layer to the document.")

    def canvasChanged(self, canvas):
        pass
