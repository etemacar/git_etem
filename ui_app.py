import os
import sys
import glob
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QLabel,
    QPushButton, QLineEdit, QMessageBox, QHBoxLayout,
    QComboBox, QCheckBox, QSlider, QTextEdit, QGroupBox, QFormLayout
)
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt

import rasterio
import pyqtgraph as pg

from core.engine import GeoEngine
from map_window import MapWindow


# ------------------ UTIL ------------------

def _find_first(pattern: str):
    hits = glob.glob(pattern)
    return hits[0] if hits else None


def _norm01(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    mn = np.nanmin(a)
    mx = np.nanmax(a)
    if not np.isfinite(mn) or not np.isfinite(mx) or abs(mx - mn) < 1e-12:
        return np.zeros_like(a, dtype=np.float32)
    return (a - mn) / (mx - mn)


def _load_tif(path: str):
    with rasterio.open(path) as ds:
        transform = ds.transform
        if ds.count >= 3:
            r = ds.read(1).astype(np.float32)
            g = ds.read(2).astype(np.float32)
            b = ds.read(3).astype(np.float32)
            rgb = np.dstack([_norm01(r), _norm01(g), _norm01(b)])
            return rgb, transform
        else:
            a = ds.read(1).astype(np.float32)
            return _norm01(a), transform


# ------------------ MAP WIDGET ------------------

class GeoTiffViewer(pg.GraphicsLayoutWidget):
    def __init__(self):
        super().__init__()
        self.setBackground("#050a08")

        self.view = self.addViewBox(lockAspect=True)
        self.view.setMouseEnabled(x=True, y=True)

        self.img_score = pg.ImageItem()
        self.view.addItem(self.img_score)

        self.scatter = pg.ScatterPlotItem()
        self.view.addItem(self.scatter)

        self.text_items = []

        self.info = pg.LabelItem(justify="left", color="#00ff99")
        self.addItem(self.info, row=1, col=0)

        self.score_transform = None
        self.score_shape = None

        self._score_lut = pg.colormap.get("viridis").getLookupTable(0.0, 1.0, 256)

        self.proxy_move = pg.SignalProxy(self.scene().sigMouseMoved, rateLimit=60, slot=self._mouse_moved)

    def clear_targets(self):
        self.scatter.setData([])
        for t in self.text_items:
            try:
                self.view.removeItem(t)
            except:
                pass
        self.text_items = []

    def load_score(self, score_tif_path: str):
        if not score_tif_path or not os.path.exists(score_tif_path):
            raise FileNotFoundError(f"Score GeoTIFF bulunamadı: {score_tif_path}")

        data, transform = _load_tif(score_tif_path)
        if data.ndim != 2:
            data = data[:, :, 0]

        data = data.astype(np.float32)
        data = np.nan_to_num(data)

        self.score_transform = transform
        self.score_shape = data.shape

        self.img_score.clear()

        vmin = np.percentile(data, 2)
        vmax = np.percentile(data, 98)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmin = float(np.min(data))
            vmax = float(np.max(data) + 1e-6)

        self.img_score.setLookupTable(self._score_lut)
        self.img_score.setImage(data, levels=(vmin, vmax), autoLevels=False)

        h, w = data.shape
        self.img_score.resetTransform()
        self.img_score.setPos(0, 0)

        self.view.setRange(xRange=(0, w), yRange=(0, h), padding=0)

    def plot_targets(self, targets):
        self.clear_targets()
        if not targets:
            return

        spots = []
        for t in targets:
            r = int(t["row"])
            c = int(t["col"])
            rank = int(t.get("rank", 0))

            spots.append({
                "pos": (c, r),
                "size": 14,
                "symbol": "star",
                "brush": pg.mkBrush(0, 255, 150, 220),
                "pen": pg.mkPen(0, 0, 0, 180),
            })

            txt = pg.TextItem(text=str(rank), color=(0, 255, 150))
            txt.setPos(c + 4, r - 4)
            self.view.addItem(txt)
            self.text_items.append(txt)

        self.scatter.setData(spots)

    def _mouse_moved(self, evt):
        if self.score_transform is None or self.score_shape is None:
            return

        pos = evt[0]
        if not self.view.sceneBoundingRect().contains(pos):
            return

        p = self.view.mapSceneToView(pos)
        x = int(p.x())
        y = int(p.y())

        H, W = self.score_shape
        if x < 0 or y < 0 or x >= W or y >= H:
            return

        lon, lat = self.score_transform * (x, y)
        self.info.setText(f"Lat: {lat:.6f}    Lon: {lon:.6f}    (row={y}, col={x})")


# ------------------ MAIN WINDOW ------------------

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ETAGEOSPITIAL — Geospatial Intelligence System")
        self.setMinimumSize(1200, 820)

        self.engine = GeoEngine()
        self.last_result = None
        self.model_results = {}
        self.project_dir = None

        root = QVBoxLayout(self)

        title = QLabel("ETAGEOSPITIAL\nGeospatial Intelligence System")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 22px; font-weight: bold; color:#00ff99;")
        root.addWidget(title)

        form = QFormLayout()
        self.lat_edit = QLineEdit("39.465")
        self.lon_edit = QLineEdit("38.564")
        self.project_edit = QLineEdit("malatya")

        form.addRow("Latitude:", self.lat_edit)
        form.addRow("Longitude:", self.lon_edit)
        form.addRow("Project Name:", self.project_edit)

        self.run_btn = QPushButton("🚀 ANALİZİ BAŞLAT")
        self.run_btn.clicked.connect(self.run_analysis)
        form.addRow(self.run_btn)

        self.status = QLabel("")
        self.status.setStyleSheet("color:#00ff99;")
        form.addRow(self.status)

        root.addLayout(form)

        self.map_view = GeoTiffViewer()
        root.addWidget(self.map_view, 1)

    def run_analysis(self):
        try:
            lat = float(self.lat_edit.text())
            lon = float(self.lon_edit.text())
            project = self.project_edit.text().strip()

            self.status.setText("⏳ Analiz çalışıyor...")
            QApplication.processEvents()

            result = self.engine.analyze_area(lat, lon, project)

            self.project_dir = result.get("project_dir")
            self.model_results = result.get("results", {})

            first_model = list(self.model_results.keys())[0]
            mr = self.model_results[first_model]

            score_path = mr.get("score_path")
            self.map_view.load_score(score_path)

            targets = mr.get("targets", [])
            fixed = []
            for i, t in enumerate(targets, start=1):
                tt = dict(t)
                tt["rank"] = i
                fixed.append(tt)

            self.map_view.plot_targets(fixed)

            self.status.setText("✅ Analiz tamamlandı. Harita yüklendi.")

        except Exception as e:
            QMessageBox.critical(self, "Hata", str(e))
            self.status.setText("❌ Hata oluştu.")

            # --- HARİTA PENCERESİNİ AÇ ---
            # İlk modelin targetlarını gösterelim (şimdilik)
            first_model = list(self.model_results.keys())[0]
            targets = self.model_results[first_model]["targets"]

            # rank ekle
            fixed = []
            for i, t in enumerate(targets, start=1):
                tt = dict(t)
                tt["rank"] = i
                fixed.append(tt)

            self.map_window = MapWindow(lat, lon, fixed)
            self.map_window.show()


# ------------------ RUN ------------------

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
