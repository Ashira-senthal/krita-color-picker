import numpy as np
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QColor, QImage, QPixmap, QPainter, QPen
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QSlider, QPushButton,
    QLineEdit, QButtonGroup, QRadioButton, QSizePolicy,
)
from krita import DockWidget, ManagedColor, Krita

from .shading import render_preview, to_bgra8

STRINGS = {
    "en": {"color": "Color", "spec": "Spec", "gloss": "Gloss", "sphere": "Sphere",
           "planar": "Planar", "intensity": "Intensity", "spread": "Spread",
           "to_canvas": "To canvas", "store": "Store", "recall": "Recall"},
    "uk": {"color": "Колір", "spec": "Блиск", "gloss": "Глянець", "sphere": "Сфера",
           "planar": "Площина", "intensity": "Інтенсивність", "spread": "Розсіювання",
           "to_canvas": "На полотно", "store": "Зберегти", "recall": "Взяти"},
}


def hsv_to_rgb(h, s, v):
    c = QColor.fromHsvF(h % 1.0, s, v)
    return c.redF(), c.greenF(), c.blueF()


class WheelWidget(QWidget):
    """HSV hue ring with a saturation/value triangle-free square for simplicity."""

    def __init__(self, on_change, parent=None):
        super().__init__(parent)
        self.on_change = on_change
        self.h, self.s, self.v = 0.0, 1.0, 1.0
        self.setMinimumSize(180, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._cache = None

    def set_hsv(self, h, s, v):
        self.h, self.s, self.v = h % 1.0, s, v
        self.update()

    def _render(self, size):
        ys, xs = np.mgrid[0:size, 0:size]
        cx = cy = (size - 1) / 2.0
        dx, dy = xs - cx, ys - cy
        r = np.sqrt(dx * dx + dy * dy) / (size / 2.0)
        ang = (np.arctan2(dy, dx) / (2 * np.pi)) % 1.0
        ring = (r <= 1.0) & (r >= 0.78)
        rgb = np.zeros((size, size, 3))
        # vectorised HSV->RGB with s=v=1
        hh = ang * 6.0
        f = hh - np.floor(hh)
        p = np.zeros_like(f)
        q = 1 - f
        t = f
        k = np.floor(hh).astype(int) % 6
        choices_r = [np.ones_like(f), q, p, p, t, np.ones_like(f)]
        choices_g = [t, np.ones_like(f), np.ones_like(f), q, p, p]
        choices_b = [p, p, t, np.ones_like(f), np.ones_like(f), q]
        rgb[..., 0] = np.choose(k, choices_r)
        rgb[..., 1] = np.choose(k, choices_g)
        rgb[..., 2] = np.choose(k, choices_b)
        return rgb * ring[..., None]

    def paintEvent(self, _):
        size = min(self.width(), self.height())
        if size < 8:
            return
        ring = self._render(size)
        qimg = QImage(to_bgra8(ring).tobytes(), size, size, size * 4, QImage.Format_RGB32)
        p = QPainter(self)
        p.drawImage(0, 0, qimg.copy(0, 0, size, size))
        cx = cy = size / 2.0
        angle = self.h * 2 * np.pi
        r_mid = size / 2.0 * 0.89
        x = cx + np.cos(angle) * r_mid
        y = cy + np.sin(angle) * r_mid
        p.setPen(QPen(QColor("white"), 2))
        p.drawEllipse(int(x) - 6, int(y) - 6, 12, 12)
        p.end()

    def mousePressEvent(self, e):
        self._pick(e.pos())

    def mouseMoveEvent(self, e):
        self._pick(e.pos())

    def _pick(self, pos):
        size = min(self.width(), self.height())
        cx = cy = size / 2.0
        dx, dy = pos.x() - cx, pos.y() - cy
        self.h = (np.arctan2(dy, dx) / (2 * np.pi)) % 1.0
        self.update()
        self.on_change(self.h, self.s, self.v)


class ColorPickerDocker(DockWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Color Picker")
        self.lang = "en"
        self.base = (0.0, 1.0, 1.0)  # HSV
        self.spec_rgb = (1.0, 1.0, 1.0)
        self.gloss = 32.0
        self.model = "sphere"
        self.target = "color"
        self.palette = [None] * 12
        self._updating = False

        root = QWidget()
        self.setWidget(root)
        layout = QVBoxLayout(root)

        top = QHBoxLayout()
        self.en_btn = QPushButton("English")
        self.uk_btn = QPushButton("Українська")
        for b, code in ((self.en_btn, "en"), (self.uk_btn, "uk")):
            b.clicked.connect(lambda _=False, c=code: self.set_language(c))
            top.addWidget(b)
        layout.addLayout(top)

        self.preview = QLabel()
        self.preview.setMinimumSize(200, 200)
        self.preview.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.preview)

        self.model_btn = QPushButton()
        self.model_btn.clicked.connect(self.toggle_model)
        layout.addWidget(self.model_btn)

        self.wheel = WheelWidget(self.on_wheel)
        layout.addWidget(self.wheel)

        self.target_group = QButtonGroup(self)
        trow = QHBoxLayout()
        self.target_btns = {}
        for key in ("color", "spec", "gloss"):
            rb = QRadioButton()
            rb.setProperty("key", key)
            rb.toggled.connect(lambda on, k=key: on and self.set_target(k))
            self.target_group.addButton(rb)
            trow.addWidget(rb)
            self.target_btns[key] = rb
        self.target_btns["color"].setChecked(True)
        layout.addLayout(trow)

        self.sliders = {}
        grid = QGridLayout()
        self.slider_labels = {}
        for row, (key, lo, hi, val) in enumerate([
            ("intensity", 0, 200, 100), ("spread", 0, 100, 50),
        ]):
            lbl = QLabel()
            s = QSlider(Qt.Horizontal)
            s.setRange(lo, hi)
            s.setValue(val)
            s.valueChanged.connect(self.refresh)
            grid.addWidget(lbl, row, 0)
            grid.addWidget(s, row, 1)
            self.sliders[key] = s
            self.slider_labels[key] = lbl
        layout.addLayout(grid)

        hexrow = QHBoxLayout()
        self.hex_edit = QLineEdit()
        self.hex_edit.editingFinished.connect(self.on_hex_edited)
        hexrow.addWidget(self.hex_edit)
        layout.addLayout(hexrow)

        self.canvas_btn = QPushButton()
        self.canvas_btn.clicked.connect(self.to_canvas)
        layout.addWidget(self.canvas_btn)

        self.palette_grid = QGridLayout()
        self.palette_buttons = []
        for i in range(12):
            b = QPushButton()
            b.setFixedSize(QSize(24, 24))
            b.clicked.connect(lambda _=False, idx=i: self.palette_click(idx))
            self.palette_grid.addWidget(b, i // 6, i % 6)
            self.palette_buttons.append(b)
        layout.addLayout(self.palette_grid)

        self.store_btn = QPushButton()
        self.store_btn.clicked.connect(self.palette_store_mode)
        self._palette_mode = "recall"
        layout.addWidget(self.store_btn)
        layout.addStretch(1)

        self.set_language("en")

    # ----- language & labels
    def set_language(self, code):
        self.lang = code
        t = STRINGS[code]
        self.target_btns["color"].setText(t["color"])
        self.target_btns["spec"].setText(t["spec"])
        self.target_btns["gloss"].setText(t["gloss"])
        self.model_btn.setText(t["sphere"] if self.model == "sphere" else t["planar"])
        self.slider_labels["intensity"].setText(t["intensity"])
        self.slider_labels["spread"].setText(t["spread"])
        self.canvas_btn.setText(t["to_canvas"])
        self.store_btn.setText(t["store"] if self._palette_mode == "store" else t["recall"])
        self.refresh()

    def toggle_model(self):
        self.model = "planar" if self.model == "sphere" else "sphere"
        self.set_language(self.lang)

    def set_target(self, key):
        self.target = key
        self.refresh()

    def palette_store_mode(self):
        self._palette_mode = "store" if self._palette_mode == "recall" else "recall"
        self.set_language(self.lang)

    # ----- color state
    def on_wheel(self, h, s, v):
        if self.target == "color":
            self.base = (h, s, v)
        elif self.target == "spec":
            self.spec_rgb = hsv_to_rgb(h, s, v)
        self.refresh()

    def on_hex_edited(self):
        c = QColor(self.hex_edit.text())
        if c.isValid():
            h, s, v, _ = c.getHsvF()
            self.base = (max(h, 0.0), s, v)
            self.refresh()

    def palette_click(self, idx):
        if self._palette_mode == "store":
            self.palette[idx] = self.base
        elif self.palette[idx] is not None:
            self.base = self.palette[idx]
        self.refresh()

    def to_canvas(self):
        app = Krita.instance()
        view = app.activeWindow().activeView() if app.activeWindow() else None
        if view is None:
            return
        r, g, b = hsv_to_rgb(*self.base)
        mc = ManagedColor("RGBA", "U8", "")
        mc.setComponents([r, g, b, 1.0])
        view.setForeGroundColor(mc)

    # ----- rendering
    def refresh(self, *_):
        if self._updating:
            return
        self._updating = True
        try:
            h, s, v = self.base
            rgb = hsv_to_rgb(h, s, v)
            self.wheel.set_hsv(h, s, v)
            intensity = self.sliders["intensity"].value() / 100.0
            spread = self.sliders["spread"].value() / 100.0
            img = render_preview(rgb, size=200, model=self.model,
                                 intensity=intensity, spread=spread,
                                 gloss=self.gloss, spec_rgb=self.spec_rgb)
            data = to_bgra8(img).tobytes()  # keep alive until copied
            qimg = QImage(data, 200, 200, 200 * 4, QImage.Format_RGB32).copy()
            self.preview.setPixmap(QPixmap.fromImage(qimg))
            qc = QColor.fromRgbF(*rgb)
            self.hex_edit.setText(qc.name().upper())
            for i, b in enumerate(self.palette_buttons):
                col = self.palette[i]
                if col is None:
                    b.setStyleSheet("background: #444; border: 1px solid #222;")
                else:
                    c = QColor.fromRgbF(*hsv_to_rgb(*col))
                    b.setStyleSheet(f"background: {c.name()}; border: 1px solid #222;")
        finally:
            self._updating = False

    # ----- Krita hooks
    def canvasChanged(self, canvas):
        pass
