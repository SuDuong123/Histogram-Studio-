"""Giao diện PyQt5 cho khảo sát histogram và nâng cao ảnh."""

import os
import json

import cv2
import matplotlib
import numpy as np
matplotlib.use("Qt5Agg")

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import QEvent, QThread, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPixmap
from PyQt5.QtWidgets import (
    QAction,
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QDoubleSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from enhancement import clahe, histogram_equalization, histogram_stretching
from evaluation import compare_images, image_metrics, psnr
from histogram import image_histograms
from threshold import otsu_threshold
from database import MySQLRepository


class ImageView(QWidget):
    """Khung hiển thị ảnh có thanh cuộn và mức zoom tương đối với ảnh vừa khung."""

    def __init__(self, title, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.title = QLabel(title)
        self.title.setObjectName("panelTitle")
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.label = QLabel("Chưa có ảnh")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setMinimumSize(160, 120)
        self.scroll.setWidget(self.label)
        layout.addWidget(self.title)
        layout.addWidget(self.scroll, 1)
        self._pixmap = None
        self._zoom = 100
        self.scroll.viewport().installEventFilter(self)

    def set_image(self, image):
        if image is None:
            self._pixmap = None
            self.label.clear()
            self.label.setText("Chưa có ảnh")
            return
        if image.ndim == 2:
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        qimage = QImage(
            rgb.data, width, height, int(rgb.strides[0]), QImage.Format_RGB888
        ).copy()
        self._pixmap = QPixmap.fromImage(qimage)
        self._refresh_pixmap()

    def set_zoom(self, value):
        self._zoom = int(value)
        self._refresh_pixmap()

    def eventFilter(self, watched, event):
        if watched is self.scroll.viewport() and event.type() == QEvent.Resize:
            self._refresh_pixmap()
        return super().eventFilter(watched, event)

    def _refresh_pixmap(self):
        if self._pixmap is None:
            return
        viewport = self.scroll.viewport().size()
        if viewport.width() <= 0 or viewport.height() <= 0:
            return
        fit = min(
            viewport.width() / self._pixmap.width(),
            viewport.height() / self._pixmap.height(),
        )
        scale = max(0.01, fit * self._zoom / 100.0)
        target_width = max(1, int(self._pixmap.width() * scale))
        target_height = max(1, int(self._pixmap.height() * scale))
        self.label.setPixmap(
            self._pixmap.scaled(
                target_width, target_height, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )
        self.label.resize(target_width, target_height)


class HistogramCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None):
        self.figure = Figure(figsize=(6, 4.5))
        self.figure.set_facecolor("#ffffff")
        self.axes = []
        super().__init__(self.figure)
        self.setParent(parent)
        self.draw_empty()

    def draw_empty(self, text="Mở ảnh để xem histogram"):
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        axis.text(0.5, 0.5, text, ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
        self.axes = [axis]
        self.draw_idle()

    def plot(self, image, mode, channel_mode, log_scale=False, channel=None):
        data = image_histograms(image, mode, channel_mode)
        colors = {"B": "#4c8bf5", "G": "#34a853", "R": "#ea4335", "Gray": "#a78bfa"}
        channel_names = {"B": "Kênh B", "G": "Kênh G", "R": "Kênh R", "Gray": "Ảnh xám"}
        labels = {
            "count": ("Số pixel", "Histogram — số pixel"),
            "normalized": ("Tỷ lệ", "Histogram chuẩn hóa — tỷ lệ pixel"),
            "cumulative": ("Pixel tích lũy", "Histogram tích lũy — số pixel"),
        }
        y_label, title = labels[mode]
        if channel == "RGB":
            selected_data = data
        else:
            if channel is None:
                channel = next(iter(data))
            if channel not in data:
                raise ValueError("Không có dữ liệu histogram cho kênh {}.".format(channel))
            selected_data = {channel: data[channel]}
        if not selected_data:
            raise ValueError("Không có dữ liệu histogram cho kênh {}.".format(channel))
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        levels = np.arange(256, dtype=np.int16)
        for channel_name, values in selected_data.items():
            color = colors.get(channel_name, "#a78bfa")
            axis.plot(
                levels,
                values,
                color=color,
                linewidth=1.6,
                drawstyle="steps-mid",
                label=channel_name,
            )
            axis.fill_between(
                levels,
                values,
                step="mid",
                color=color,
                alpha=0.16 if channel == "RGB" else 0.22,
                linewidth=0,
            )
        axis.set_facecolor("#f8fafc")
        title_prefix = "RGB gộp" if channel == "RGB" else channel_names.get(channel, channel)
        axis.set_title(
            "{} — {}".format(title_prefix, title),
            loc="left",
            fontsize=10,
            pad=8,
        )
        axis.set_ylabel(y_label, fontsize=9, labelpad=6)
        axis.set_xlabel("Mức cường độ (0–255)", fontsize=9, labelpad=6)
        axis.set_xlim(0, 255)
        axis.set_xticks((0, 64, 128, 192, 255))
        axis.tick_params(axis="both", labelsize=9, length=4)
        axis.grid(axis="y", which="major", color="#64748b", alpha=0.22, linewidth=0.8)
        if log_scale:
            axis.set_yscale("log")
        if channel == "RGB":
            axis.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8)
        self.axes = [axis]
        self.figure.tight_layout()
        self.draw_idle()


class HistogramPanel(QWidget):
    """Một biểu đồ lớn với các tab kênh B/G/R hoặc Gray."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        layout.addWidget(self.tabs)
        self.channels = ()
        self.canvases = {}
        self._set_channels(("Gray",))
        self.canvases["Gray"].draw_empty()

    def _set_channels(self, channels):
        channels = tuple(channels)
        if channels == self.channels:
            return
        while self.tabs.count():
            widget = self.tabs.widget(0)
            self.tabs.removeTab(0)
            widget.deleteLater()
        colors = {"B": "#4c8bf5", "G": "#34a853", "R": "#ea4335", "Gray": "#a78bfa"}
        self.channels = channels
        self.canvases = {}
        for channel in channels:
            canvas = HistogramCanvas()
            labels = {"RGB": "RGB gộp", "Gray": "Xám"}
            label = labels.get(channel, channel)
            self.tabs.addTab(canvas, label)
            if channel in colors:
                self.tabs.tabBar().setTabTextColor(
                    self.tabs.count() - 1, QColor(colors[channel])
                )
            self.canvases[channel] = canvas

    def draw_empty(self, text):
        self._set_channels(("Gray",))
        self.canvases["Gray"].draw_empty(text)

    def plot(self, image, mode, channel_mode, log_scale=False):
        if image.ndim == 2 or channel_mode == "gray":
            channels = ("Gray",)
        else:
            channels = ("RGB", "B", "G", "R")
        selected = self.tabs.currentWidget()
        selected_channel = None
        if selected is not None:
            for channel, canvas in self.canvases.items():
                if canvas is selected:
                    selected_channel = channel
                    break
        self._set_channels(channels)
        if selected_channel in channels:
            self.tabs.setCurrentIndex(channels.index(selected_channel))
        for channel in channels:
            self.canvases[channel].plot(
                image, mode, channel_mode, log_scale, channel=channel
            )


class ProcessingWorker(QThread):
    completed = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(self, operation, image, parameters):
        super().__init__()
        self.operation = operation
        self.image = image
        self.parameters = parameters

    def run(self):
        try:
            if self.operation == "stretch":
                result = histogram_stretching(self.image)
                threshold = None
            elif self.operation == "equalize":
                result = histogram_equalization(self.image)
                threshold = None
            elif self.operation == "clahe":
                result = clahe(self.image, **self.parameters)
                threshold = None
            elif self.operation == "otsu":
                threshold, result = otsu_threshold(self.image)
            else:
                raise ValueError("Thao tác xử lý không được hỗ trợ.")
            self.completed.emit(result, threshold)
        except Exception as error:
            self.failed.emit(str(error))


class HistoryDialog(QDialog):
    """Tra cứu các lần chạy và mở so sánh ảnh kết quả đã lưu."""

    def __init__(self, repository, records, parent=None):
        super().__init__(parent)
        self.repository = repository
        self.records = records
        self.setWindowTitle("Lịch sử xử lý trong MySQL")
        self.resize(1150, 620)
        layout = QVBoxLayout(self)
        self.table = QTableWidget(len(records), 10)
        self.table.setHorizontalHeaderLabels(
            [
                "ID",
                "Ảnh",
                "Thuật toán",
                "Tham số",
                "Mean",
                "Độ lệch chuẩn",
                "Entropy",
                "PSNR (dB)",
                "Otsu",
                "Thời gian",
            ]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        for row, record in enumerate(records):
            params = json.loads(record["parameters_json"])
            values = (
                record["id"],
                record["file_name"],
                record["method"],
                json.dumps(params, ensure_ascii=False),
                "{:.3f}".format(record["mean_result"]),
                "{:.3f}".format(record["std_result"]),
                "{:.3f}".format(record["entropy_result"]),
                self._psnr_text(record),
                "—" if record["threshold_otsu"] is None else record["threshold_otsu"],
                str(record["created_at"]),
            )
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(str(value)))
        layout.addWidget(self.table, 1)

        footer = QHBoxLayout()
        self.compare_selected_button = QPushButton("So sánh 2 dòng đã chọn")
        self.compare_selected_button.setEnabled(False)
        self.compare_selected_button.clicked.connect(self.compare_selected)
        close_button = QPushButton("Đóng")
        close_button.clicked.connect(self.accept)
        footer.addWidget(QLabel("Giữ Ctrl và chọn hai kết quả để so sánh ảnh/chỉ số."))
        footer.addStretch(1)
        footer.addWidget(self.compare_selected_button)
        footer.addWidget(close_button)
        layout.addLayout(footer)
        self.table.selectionModel().selectionChanged.connect(self._selection_changed)

    @staticmethod
    def _psnr_text(record):
        if record["psnr_infinite"]:
            return "∞ (giống hệt)"
        value = record["psnr_db"]
        return "—" if value is None else "{:.3f}".format(value)

    def _selection_changed(self, *_):
        selected_rows = {index.row() for index in self.table.selectedIndexes()}
        self.compare_selected_button.setEnabled(len(selected_rows) == 2)

    def compare_selected(self):
        selected_rows = sorted({index.row() for index in self.table.selectedIndexes()})
        if len(selected_rows) != 2:
            return
        records = [self.records[index] for index in selected_rows]
        try:
            images = [self.repository.load_result(record["id"]) for record in records]
        except Exception as error:
            QMessageBox.critical(self, "Không thể mở kết quả", str(error))
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("So sánh hai kết quả đã lưu")
        dialog.resize(950, 650)
        layout = QVBoxLayout(dialog)
        image_row = QHBoxLayout()
        for index, (record, image) in enumerate(zip(records, images), start=1):
            view = ImageView(
                "LẦN {} — {} / {}".format(index, record["file_name"], record["method"])
            )
            view.set_image(image)
            image_row.addWidget(view)
        layout.addLayout(image_row, 1)

        metric_rows = (
            ("Mean", "mean_result", lambda record: "{:.4f}".format(record["mean_result"])),
            ("Standard Deviation", "std_result", lambda record: "{:.4f}".format(record["std_result"])),
            ("Entropy (bit/pixel)", "entropy_result", lambda record: "{:.4f}".format(record["entropy_result"])),
            ("PSNR so với ảnh gốc (dB)", "psnr_db", self._psnr_text),
            (
                "Ngưỡng Otsu",
                "threshold_otsu",
                lambda record: "—" if record["threshold_otsu"] is None else str(record["threshold_otsu"]),
            ),
        )
        table = QTableWidget(len(metric_rows), 3)
        table.setHorizontalHeaderLabels(["Chỉ số", "Lần chạy 1", "Lần chạy 2"])
        for row, (label, _, formatter) in enumerate(metric_rows):
            table.setItem(row, 0, QTableWidgetItem(label))
            for column, record in enumerate(records, start=1):
                table.setItem(row, column, QTableWidgetItem(formatter(record)))
        table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(table)
        note = QLabel(
            "PSNR trong bảng của từng lần chạy được tính so với ảnh gốc tương ứng; "
            "không phải PSNR trực tiếp giữa hai ảnh khác nội dung."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        dialog.exec_()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Histogram Studio — Xử lý ảnh số")
        self.resize(1420, 900)
        self.setMinimumSize(1080, 700)
        self.original = None
        self.result = None
        self.previous_result = None
        self.result_metadata = None
        self.previous_result_metadata = None
        self.active_operation = None
        self.active_parameters = {}
        self.active_input_source = "original"
        self.current_path = None
        self.otsu_value = None
        self.worker = None
        self._build_menu()
        self._build_ui()
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Sẵn sàng — mở ảnh để bắt đầu.")
        self.db_status_label = QLabel("MySQL: đang kiểm tra…")
        self.statusBar().addPermanentWidget(self.db_status_label)
        self._check_database_connection()
        self._update_enabled()

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("Tệp")
        open_action = QAction("Mở ảnh…", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_image)
        save_action = QAction("Lưu ảnh kết quả…", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_image)
        exit_action = QAction("Thoát", self)
        exit_action.triggered.connect(self.close)
        file_menu.addActions([open_action, save_action])
        file_menu.addSeparator()
        file_menu.addAction(exit_action)

        edit_menu = self.menuBar().addMenu("Chỉnh sửa")
        undo_action = QAction("Hoàn tác kết quả gần nhất", self)
        undo_action.setShortcut("Ctrl+Z")
        undo_action.triggered.connect(self.undo)
        restore_action = QAction("Khôi phục ảnh gốc", self)
        restore_action.triggered.connect(self.restore_original)
        edit_menu.addActions([undo_action, restore_action])

        help_menu = self.menuBar().addMenu("Trợ giúp")
        guide_action = QAction("Hướng dẫn sử dụng", self)
        guide_action.triggered.connect(self.show_help)
        about_action = QAction("Thông tin chương trình", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addActions([guide_action, about_action])

    def _build_ui(self):
        root = QWidget()
        outer = QVBoxLayout(root)
        header = QLabel("HISTOGRAM STUDIO")
        header.setObjectName("appTitle")
        subtitle = QLabel("Phân tích phân bố mức sáng và nâng cao chất lượng ảnh")
        subtitle.setObjectName("subtitle")
        outer.addWidget(header)
        outer.addWidget(subtitle)

        splitter = QSplitter(Qt.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        image_row = QHBoxLayout()
        self.original_view = ImageView("ẢNH GỐC")
        self.result_view = ImageView("ẢNH SAU XỬ LÝ")
        image_row.addWidget(self.original_view)
        image_row.addWidget(self.result_view)
        left_layout.addLayout(image_row, 3)

        zoom_row = QHBoxLayout()
        zoom_row.addWidget(QLabel("Thu nhỏ / phóng to:"))
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(25, 200)
        self.zoom_slider.setValue(100)
        self.zoom_label = QLabel("Vừa khung")
        self.zoom_slider.valueChanged.connect(self._set_zoom)
        zoom_row.addWidget(self.zoom_slider, 1)
        zoom_row.addWidget(self.zoom_label)
        left_layout.addLayout(zoom_row)

        self.info_label = QLabel("Thông tin ảnh sẽ xuất hiện tại đây.")
        self.info_label.setObjectName("infoLabel")
        left_layout.addWidget(self.info_label)
        self.metrics_table = QTableWidget(4, 3)
        self.metrics_table.setHorizontalHeaderLabels(["Chỉ số", "Ảnh gốc", "Ảnh xử lý"])
        self.metrics_table.setVerticalHeaderLabels([])
        self.metrics_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.metrics_table.setSelectionMode(QTableWidget.NoSelection)
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        self.metrics_table.horizontalHeader().setDefaultSectionSize(130)
        for row, name in enumerate(("Mean", "Standard Deviation", "Entropy (bit/pixel)", "PSNR so với gốc (dB)")):
            self.metrics_table.setItem(row, 0, QTableWidgetItem(name))
        left_layout.addWidget(self.metrics_table, 1)
        self.otsu_label = QLabel("Ngưỡng Otsu: —")
        self.otsu_label.setObjectName("infoLabel")
        left_layout.addWidget(self.otsu_label)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        self._build_controls(right_layout)
        chart_group = QGroupBox("PHÂN TÍCH HISTOGRAM")
        chart_layout = QVBoxLayout(chart_group)
        chart_options = QHBoxLayout()
        chart_options.addWidget(QLabel("Biểu diễn:"))
        self.channel_combo = QComboBox()
        self.channel_combo.addItem("RGB — biểu đồ B, G, R riêng", "rgb")
        self.channel_combo.addItem("Ảnh xám / độ sáng tổng hợp", "gray")
        self.chart_mode_combo = QComboBox()
        self.chart_mode_combo.addItem("Số lượng pixel", "count")
        self.chart_mode_combo.addItem("Histogram chuẩn hóa", "normalized")
        self.chart_mode_combo.addItem("Histogram tích lũy", "cumulative")
        self.log_scale_check = QCheckBox("Log Y — xem rõ cột nhỏ")
        self.log_scale_check.setChecked(True)
        self.log_scale_check.setToolTip(
            "Dùng thang logarit cho trục Y để xem rõ các cột histogram nhỏ."
        )
        self.channel_combo.currentIndexChanged.connect(self.refresh_charts)
        self.chart_mode_combo.currentIndexChanged.connect(self.refresh_charts)
        self.log_scale_check.toggled.connect(self.refresh_charts)
        chart_options.addWidget(self.channel_combo, 1)
        chart_options.addWidget(self.chart_mode_combo, 1)
        chart_options.addWidget(self.log_scale_check)
        chart_layout.addLayout(chart_options)
        self.chart_tabs = QTabWidget()
        self.original_chart = HistogramPanel()
        self.result_chart = HistogramPanel()
        self.chart_tabs.addTab(self.original_chart, "Ảnh gốc")
        self.chart_tabs.addTab(self.result_chart, "Ảnh xử lý")
        chart_layout.addWidget(self.chart_tabs, 1)
        right_layout.addWidget(chart_group, 1)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 4)
        outer.addWidget(splitter, 1)
        self.setCentralWidget(root)
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #111827; color: #e5e7eb; }
            QMenuBar, QMenu { background: #1f2937; color: #e5e7eb; }
            QMenuBar::item:selected, QMenu::item:selected { background: #374151; }
            QGroupBox { border: 1px solid #374151; border-radius: 8px; margin-top: 10px;
                        padding: 10px; font-weight: 600; color: #cbd5e1; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QLabel#appTitle { font-size: 23px; font-weight: 700; color: #93c5fd; }
            QLabel#subtitle { color: #9ca3af; padding-bottom: 5px; }
            QLabel#panelTitle { font-weight: 700; color: #cbd5e1; padding: 5px; }
            QLabel#infoLabel { color: #cbd5e1; padding: 4px; }
            QScrollArea { background: #0b1220; border: 1px solid #374151; border-radius: 6px; }
            QPushButton { background: #263449; border: 1px solid #3b4b62; border-radius: 5px;
                          padding: 7px; color: #e5e7eb; }
            QPushButton:hover { background: #344967; }
            QPushButton:disabled { color: #6b7280; background: #1f2937; }
            QComboBox, QSpinBox, QDoubleSpinBox { background: #1f2937; border: 1px solid #4b5563;
                                                  border-radius: 4px; padding: 4px; }
            QTableWidget { background: #172033; gridline-color: #374151; }
            QHeaderView::section { background: #263449; padding: 5px; border: 0; }
            QTabWidget::pane { border: 1px solid #374151; }
            QTabBar::tab { background: #1f2937; padding: 7px 12px; }
            QTabBar::tab:selected { background: #344967; }
            QStatusBar { background: #1f2937; color: #cbd5e1; }
            """
        )

    def _build_controls(self, parent_layout):
        group = QGroupBox("CHỨC NĂNG")
        layout = QVBoxLayout(group)
        histogram_row = QHBoxLayout()
        self.hist_count_button = QPushButton("Tính Histogram")
        self.hist_norm_button = QPushButton("Histogram chuẩn hóa")
        self.hist_cumulative_button = QPushButton("Histogram tích lũy")
        self.hist_count_button.clicked.connect(lambda: self._set_chart_mode("count"))
        self.hist_norm_button.clicked.connect(lambda: self._set_chart_mode("normalized"))
        self.hist_cumulative_button.clicked.connect(lambda: self._set_chart_mode("cumulative"))
        histogram_row.addWidget(self.hist_count_button)
        histogram_row.addWidget(self.hist_norm_button)
        histogram_row.addWidget(self.hist_cumulative_button)
        layout.addLayout(histogram_row)

        processing_row = QHBoxLayout()
        self.stretch_button = QPushButton("Kéo giãn")
        self.equalize_button = QPushButton("Cân bằng")
        self.clahe_button = QPushButton("CLAHE")
        self.otsu_button = QPushButton("Otsu")
        self.stretch_button.clicked.connect(lambda: self.run_operation("stretch"))
        self.equalize_button.clicked.connect(lambda: self.run_operation("equalize"))
        self.clahe_button.clicked.connect(lambda: self.run_operation("clahe"))
        self.otsu_button.clicked.connect(lambda: self.run_operation("otsu"))
        for button in (self.stretch_button, self.equalize_button, self.clahe_button, self.otsu_button):
            processing_row.addWidget(button)
        layout.addLayout(processing_row)

        settings_row = QHBoxLayout()
        self.clip_spin = QDoubleSpinBox()
        self.clip_spin.setRange(0.1, 40.0)
        self.clip_spin.setSingleStep(0.5)
        self.clip_spin.setValue(2.0)
        self.tile_spin = QSpinBox()
        self.tile_spin.setRange(1, 32)
        self.tile_spin.setValue(8)
        self.use_result_check = QPushButton("Đầu vào: Ảnh gốc")
        self.use_result_check.setCheckable(True)
        self.use_result_check.toggled.connect(self._update_source_label)
        settings_row.addWidget(QLabel("Clip Limit"))
        settings_row.addWidget(self.clip_spin)
        settings_row.addWidget(QLabel("Tile Grid"))
        settings_row.addWidget(self.tile_spin)
        settings_row.addWidget(self.use_result_check)
        layout.addLayout(settings_row)

        actions_row = QHBoxLayout()
        self.compare_button = QPushButton("So sánh kết quả")
        self.save_button = QPushButton("Lưu ảnh")
        self.undo_button = QPushButton("Hoàn tác")
        self.restore_button = QPushButton("Khôi phục ảnh gốc")
        self.save_db_button = QPushButton("Lưu kết quả vào CSDL")
        self.history_button = QPushButton("Lịch sử / so sánh nhiều ảnh")
        self.compare_button.clicked.connect(self.show_comparison)
        self.save_button.clicked.connect(self.save_image)
        self.undo_button.clicked.connect(self.undo)
        self.restore_button.clicked.connect(self.restore_original)
        self.save_db_button.clicked.connect(self.save_result_to_database)
        self.history_button.clicked.connect(self.show_database_history)
        for button in (self.compare_button, self.save_button, self.undo_button, self.restore_button):
            actions_row.addWidget(button)
        layout.addLayout(actions_row)
        database_row = QHBoxLayout()
        database_row.addWidget(self.save_db_button)
        database_row.addWidget(self.history_button)
        layout.addLayout(database_row)
        parent_layout.addWidget(group)

    def _set_zoom(self, value):
        self.original_view.set_zoom(value)
        self.result_view.set_zoom(value)
        self.zoom_label.setText("{}%".format(value) if value != 100 else "Vừa khung")

    def _set_chart_mode(self, mode):
        index = self.chart_mode_combo.findData(mode)
        if index >= 0:
            self.chart_mode_combo.setCurrentIndex(index)
        self.refresh_charts()

    def _update_source_label(self, checked):
        self.use_result_check.setText("Đầu vào: Kết quả" if checked else "Đầu vào: Ảnh gốc")

    def _set_database_status(self, connected, message=None):
        if connected:
            self.db_status_label.setText("MySQL: đã kết nối")
            self.db_status_label.setToolTip("Đã kết nối tới xla_histogram.")
        else:
            self.db_status_label.setText("MySQL: chưa kết nối")
            self.db_status_label.setToolTip(message or "Không thể kết nối tới MySQL.")

    def _check_database_connection(self):
        try:
            MySQLRepository().test_connection()
        except Exception as error:
            self._set_database_status(False, str(error))
        else:
            self._set_database_status(True)

    def _update_enabled(self):
        has_image = self.original is not None
        has_result = self.result is not None
        for button in (
            self.hist_count_button, self.hist_norm_button, self.hist_cumulative_button,
            self.stretch_button, self.equalize_button, self.clahe_button, self.otsu_button,
            self.restore_button,
        ):
            button.setEnabled(has_image and self.worker is None)
        self.use_result_check.setEnabled(has_result and self.worker is None)
        if not has_result:
            self.use_result_check.setChecked(False)
        for button in (self.compare_button, self.save_button, self.undo_button, self.save_db_button):
            button.setEnabled(has_result and self.worker is None)
        self.history_button.setEnabled(self.worker is None)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn ảnh", "", "Ảnh (*.jpg *.jpeg *.png *.bmp)"
        )
        if not path:
            return
        try:
            raw = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError("OpenCV không giải mã được tệp ảnh.")
            if image.ndim == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            elif image.ndim == 3 and image.shape[2] != 3:
                raise ValueError("Không hỗ trợ ảnh có số kênh khác 1, 3 hoặc 4.")
            if image.dtype != np.uint8:
                raise ValueError("Chỉ hỗ trợ ảnh 8-bit (uint8).")
            self.original = image.copy()
            self.result = None
            self.previous_result = None
            self.result_metadata = None
            self.previous_result_metadata = None
            self.current_path = path
            self.otsu_value = None
            self.use_result_check.setChecked(False)
            self.original_view.set_image(self.original)
            self.result_view.set_image(None)
            self.otsu_label.setText("Ngưỡng Otsu: —")
            self._update_info()
            self._update_metrics()
            self.refresh_charts()
            self._update_enabled()
            self.statusBar().showMessage("Đã mở: {}".format(os.path.basename(path)))
        except Exception as error:
            QMessageBox.warning(self, "Không thể mở ảnh", str(error))

    def save_image(self):
        image = self.result if self.result is not None else self.original
        if image is None:
            return
        default_name = "ket_qua.png"
        if self.current_path:
            default_name = os.path.splitext(os.path.basename(self.current_path))[0] + "_ketqua.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "Lưu ảnh", default_name, "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)"
        )
        if not path:
            return
        extension = os.path.splitext(path)[1].lower()
        if extension not in (".png", ".jpg", ".jpeg", ".bmp"):
            path += ".png"
            extension = ".png"
        try:
            success, encoded = cv2.imencode(extension, image)
            if not success:
                raise OSError("OpenCV không mã hóa được ảnh với định dạng đã chọn.")
            encoded.tofile(path)
            self.statusBar().showMessage("Đã lưu ảnh: {}".format(os.path.basename(path)))
        except Exception as error:
            QMessageBox.critical(self, "Không thể lưu ảnh", str(error))

    def save_result_to_database(self):
        if self.original is None or self.result is None:
            return
        method_names = {
            "stretch": "Histogram Stretching",
            "equalize": "Histogram Equalization",
            "clahe": "CLAHE",
            "otsu": "Otsu Thresholding",
        }
        operation = (self.result_metadata or {}).get("operation")
        method = method_names.get(operation, "Image Processing")
        parameters = (self.result_metadata or {}).get("parameters", {})
        input_source = (self.result_metadata or {}).get("input_source", "original")
        try:
            repository = MySQLRepository()
            run_id = repository.save_run(
                self.original,
                self.result,
                self.current_path or "image",
                method,
                parameters=parameters,
                threshold_otsu=self.otsu_value,
                input_source=input_source,
            )
            self._set_database_status(True)
            self.statusBar().showMessage("Đã lưu lần xử lý #{} vào MySQL.".format(run_id))
            QMessageBox.information(
                self,
                "Đã lưu vào CSDL",
                "Đã lưu thông tin, histogram và ảnh của lần xử lý #{}.\n"
                "Ảnh được lưu trong thư mục data, không nhúng BLOB vào MySQL.".format(run_id),
            )
        except Exception as error:
            self._set_database_status(False, str(error))
            QMessageBox.critical(self, "Không thể lưu vào MySQL", str(error))

    def show_database_history(self):
        try:
            repository = MySQLRepository()
            records = repository.list_runs()
            self._set_database_status(True)
            if not records:
                QMessageBox.information(self, "Lịch sử MySQL", "Chưa có lần xử lý nào được lưu.")
                return
            dialog = HistoryDialog(repository, records, self)
            dialog.exec_()
        except Exception as error:
            self._set_database_status(False, str(error))
            QMessageBox.critical(self, "Không thể đọc lịch sử MySQL", str(error))

    def run_operation(self, operation):
        if self.original is None or self.worker is not None:
            return
        use_result = self.use_result_check.isChecked() and self.result is not None
        source = self.result if use_result else self.original
        parameters = {}
        if operation == "clahe":
            parameters = {
                "clip_limit": self.clip_spin.value(),
                "tile_grid_size": self.tile_spin.value(),
            }
        self.active_operation = operation
        self.active_parameters = parameters.copy()
        self.active_input_source = "result" if use_result else "original"
        self.worker = ProcessingWorker(operation, source.copy(), parameters)
        self.worker.completed.connect(self._operation_completed)
        self.worker.failed.connect(self._operation_failed)
        self.worker.finished.connect(self._worker_finished)
        self._update_enabled()
        self.statusBar().showMessage("Đang xử lý…")
        self.worker.start()

    def _operation_completed(self, image, threshold):
        self.previous_result = None if self.result is None else self.result.copy()
        self.previous_result_metadata = (
            None if self.result_metadata is None else self.result_metadata.copy()
        )
        self.result = image.copy()
        self.result_metadata = {
            "operation": self.active_operation,
            "parameters": self.active_parameters.copy(),
            "input_source": self.active_input_source,
            "threshold_otsu": threshold,
        }
        self.otsu_value = threshold
        self.result_view.set_image(self.result)
        if threshold is None:
            self.otsu_label.setText("Ngưỡng Otsu: —")
        else:
            self.otsu_label.setText("Ngưỡng Otsu: {}".format(threshold))
        self._update_info()
        self._update_metrics()
        self.refresh_charts()
        self.statusBar().showMessage("Xử lý hoàn tất.")

    def _operation_failed(self, message):
        self.statusBar().showMessage("Xử lý thất bại.")
        QMessageBox.critical(self, "Lỗi xử lý ảnh", message)

    def _worker_finished(self):
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.deleteLater()
        self._update_enabled()

    def undo(self):
        if self.previous_result is None:
            self.restore_original()
            return
        self.result = self.previous_result
        self.result_metadata = self.previous_result_metadata
        self.previous_result = None
        self.previous_result_metadata = None
        self.otsu_value = (
            None
            if self.result_metadata is None
            else self.result_metadata.get("threshold_otsu")
        )
        self.result_view.set_image(self.result)
        otsu_text = "—" if self.otsu_value is None else str(self.otsu_value)
        self.otsu_label.setText("Ngưỡng Otsu: {}".format(otsu_text))
        self._update_info()
        self._update_metrics()
        self.refresh_charts()
        self._update_enabled()
        self.statusBar().showMessage("Đã hoàn tác một bước.")

    def restore_original(self):
        if self.original is None:
            return
        self.result = None
        self.previous_result = None
        self.result_metadata = None
        self.previous_result_metadata = None
        self.otsu_value = None
        self.result_view.set_image(None)
        self.otsu_label.setText("Ngưỡng Otsu: —")
        self.use_result_check.setChecked(False)
        self._update_info()
        self._update_metrics()
        self.refresh_charts()
        self._update_enabled()
        self.statusBar().showMessage("Đã khôi phục ảnh gốc.")

    def _update_info(self):
        if self.original is None:
            self.info_label.setText("Thông tin ảnh sẽ xuất hiện tại đây.")
            return
        height, width = self.original.shape[:2]
        kind = "Ảnh xám" if self.original.ndim == 2 else "Ảnh màu BGR"
        result_text = "Có ảnh kết quả" if self.result is not None else "Chưa xử lý"
        self.info_label.setText(
            "{} × {} px  |  {:,} pixel  |  {}  |  {}".format(
                width, height, width * height, kind, result_text
            )
        )

    def _update_metrics(self):
        if self.original is None:
            for row in range(4):
                self.metrics_table.setItem(row, 1, QTableWidgetItem("—"))
                self.metrics_table.setItem(row, 2, QTableWidgetItem("—"))
            return
        before = image_metrics(self.original)
        after = image_metrics(self.result) if self.result is not None else None
        values = (
            (before["mean"], after["mean"] if after else None),
            (before["std"], after["std"] if after else None),
            (before["entropy"], after["entropy"] if after else None),
        )
        for row, pair in enumerate(values):
            for column, value in enumerate(pair, start=1):
                text = "—" if value is None else "{:.4f}".format(value)
                self.metrics_table.setItem(row, column, QTableWidgetItem(text))
        psnr_value = psnr(self.original, self.result) if self.result is not None else None
        psnr_text = "—"
        if psnr_value is not None:
            psnr_text = "∞ (giống hệt)" if np.isinf(psnr_value) else "{:.3f}".format(psnr_value)
        self.metrics_table.setItem(3, 1, QTableWidgetItem("—"))
        self.metrics_table.setItem(3, 2, QTableWidgetItem(psnr_text))

    def refresh_charts(self):
        if not hasattr(self, "original_chart"):
            return
        mode = self.chart_mode_combo.currentData()
        channel_mode = self.channel_combo.currentData()
        log_scale = self.log_scale_check.isChecked()
        for canvas, image, label in (
            (self.original_chart, self.original, "Chưa có ảnh gốc"),
            (self.result_chart, self.result, "Chưa có ảnh kết quả"),
        ):
            if image is None:
                canvas.draw_empty(label)
            else:
                try:
                    canvas.plot(image, mode, channel_mode, log_scale)
                except (TypeError, ValueError) as error:
                    canvas.draw_empty(str(error))

    def show_comparison(self):
        if self.original is None or self.result is None:
            return
        report = compare_images(self.original, self.result)
        dialog = QDialog(self)
        dialog.setWindowTitle("So sánh trước và sau xử lý")
        dialog.resize(900, 600)
        layout = QVBoxLayout(dialog)
        views = QHBoxLayout()
        views.addWidget(ImageView("ẢNH GỐC"))
        views.addWidget(ImageView("ẢNH SAU XỬ LÝ"))
        layout.addLayout(views, 1)
        views.itemAt(0).widget().set_image(self.original)
        views.itemAt(1).widget().set_image(self.result)
        table = QTableWidget(4, 3)
        table.setHorizontalHeaderLabels(["Chỉ số", "Ảnh gốc", "Ảnh xử lý"])
        rows = [
            ("Mean (độ sáng)", report["before"]["mean"], report["after"]["mean"]),
            ("Standard Deviation", report["before"]["std"], report["after"]["std"]),
            ("Entropy (bit/pixel)", report["before"]["entropy"], report["after"]["entropy"]),
            ("PSNR so với gốc (dB)", "—", report["psnr"]),
        ]
        for row, values in enumerate(rows):
            table.setItem(row, 0, QTableWidgetItem(str(values[0])))
            for column, value in enumerate(values[1:], start=1):
                if isinstance(value, str):
                    text = value
                elif np.isinf(value):
                    text = "∞ (giống hệt)"
                else:
                    text = "{:.4f}".format(value)
                table.setItem(row, column, QTableWidgetItem(text))
        table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(table)
        note = QLabel(
            "Mean, độ lệch chuẩn và entropy tính trên độ sáng ảnh xám; PSNR dùng ảnh xám. "
            "Không nên kết luận chất lượng chỉ từ một chỉ số."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        dialog.exec_()

    def show_help(self):
        QMessageBox.information(
            self,
            "Hướng dẫn",
            "1. Mở ảnh JPG/JPEG/PNG/BMP.\n"
            "2. Chọn kiểu histogram và số lượng / chuẩn hóa / tích lũy để xem biểu đồ.\n"
            "3. Chọn Kéo giãn, Cân bằng, CLAHE hoặc Otsu. Mỗi thao tác mặc định "
            "đọc ảnh gốc; bật “Đầu vào: Kết quả” để dùng kết quả hiện tại.\n"
            "4. Xem các chỉ số, dùng So sánh kết quả, Lưu ảnh hoặc Khôi phục ảnh gốc.\n"
            "CLAHE cho phép điều chỉnh Clip Limit và Tile Grid Size.",
        )

    def show_about(self):
        QMessageBox.about(
            self,
            "Thông tin chương trình",
            "Histogram Studio\nBài tập lớn Xử lý ảnh số\n"
            "Python, OpenCV, NumPy, Matplotlib và PyQt5.\n"
            "Histogram, chuẩn hóa, tích lũy, kéo giãn, cân bằng thủ công, CLAHE và Otsu.",
        )

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "Đang xử lý", "Vui lòng đợi tác vụ hiện tại hoàn tất.")
            event.ignore()
            return
        event.accept()
