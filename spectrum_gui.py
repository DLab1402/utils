import json
import os
import sys
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

# Import core functions from your existing spectrum.py
from spectrum import (
    compute_hilbert_spectrum,
    compute_wavelet_spectrum,
    decompose_signal,
)


class DecomposeWorker(QThread):
    """Runs signal decomposition in a background thread to prevent UI freezing."""

    finished = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)

    def __init__(self, signal: np.ndarray, method: str, kwargs: Dict[str, Any]):
        super().__init__()
        self.signal = signal
        self.method = method
        self.kwargs = kwargs

    def run(self):
        try:
            imfs = decompose_signal(self.signal, method=self.method, **self.kwargs)
            self.finished.emit(imfs)
        except Exception as exc:
            self.error.emit(str(exc))


class SpectrumWorker(QThread):
    """Runs time-frequency spectrum calculation in a background thread."""

    finished = pyqtSignal(np.ndarray, np.ndarray, np.ndarray)
    error = pyqtSignal(str)

    def __init__(
        self,
        active_imfs: np.ndarray,
        fs: float,
        method: str,
        kwargs: Dict[str, Any],
    ):
        super().__init__()
        self.active_imfs = active_imfs
        self.fs = fs
        self.method = method
        self.kwargs = kwargs

    def run(self):
        try:
            if self.method == "hilbert":
                t, freqs, power = compute_hilbert_spectrum(
                    self.active_imfs, fs=self.fs, **self.kwargs
                )
            elif self.method == "wavelet":
                reconstructed = np.sum(self.active_imfs, axis=0)
                t, freqs, power = compute_wavelet_spectrum(
                    reconstructed, fs=self.fs, **self.kwargs
                )
            else:
                raise ValueError(f"Unsupported spectrum method: {self.method}")
            self.finished.emit(t, freqs, power)
        except Exception as exc:
            self.error.emit(str(exc))


class PPGAnalyzerGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PPG Decomposition & Time-Frequency Spectrum Analyzer")
        self.resize(1450, 920)

        # Data & state
        self.current_folder: str = ""
        self.ppg_signal: Optional[np.ndarray] = None
        self.imfs: Optional[np.ndarray] = None
        self.imf_checkboxes: List[QCheckBox] = []
        self.tf_data: Optional[tuple] = None  # (t, freqs, power)

        self._decomp_worker: Optional[DecomposeWorker] = None
        self._spec_worker: Optional[SpectrumWorker] = None

        self._init_ui()

    # -------------------------------------------------------------------------
    # UI Construction
    # -------------------------------------------------------------------------
    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # Left Panel (Controls wrapped in scroll area for smaller screens)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(360)
        left_scroll.setMaximumWidth(450)

        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setSpacing(10)

        left_layout.addWidget(self._build_data_group())
        left_layout.addWidget(self._build_decomp_group())
        left_layout.addWidget(self._build_imf_selection_group())
        left_layout.addWidget(self._build_spectrum_group())
        left_layout.addStretch()

        left_scroll.setWidget(left_container)
        splitter.addWidget(left_scroll)

        # Right Panel (Matplotlib Canvas + Toolbar)
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.figure = Figure(figsize=(10, 8), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas)
        splitter.addWidget(right_widget)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        self._draw_empty_canvas()

    def _build_data_group(self) -> QGroupBox:
        group = QGroupBox("1. Dataset Loader (JSON)")
        layout = QVBoxLayout(group)

        folder_row = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Select folder containing JSON files...")
        self.folder_edit.setReadOnly(True)
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self._select_folder)
        folder_row.addWidget(self.folder_edit)
        folder_row.addWidget(btn_browse)
        layout.addLayout(folder_row)

        self.file_list = QListWidget()
        self.file_list.setMaximumHeight(120)
        self.file_list.currentTextChanged.connect(self._load_selected_json)
        layout.addWidget(self.file_list)

        fs_row = QFormLayout()
        self.fs_spin = QDoubleSpinBox()
        self.fs_spin.setRange(1.0, 10000.0)
        self.fs_spin.setValue(60.0)
        self.fs_spin.setSuffix(" Hz")
        self.fs_spin.valueChanged.connect(self._on_fs_changed)
        fs_row.addRow("Sampling Rate (fs):", self.fs_spin)
        layout.addLayout(fs_row)

        return group

    def _build_decomp_group(self) -> QGroupBox:
        group = QGroupBox("2. Signal Decomposition")
        layout = QVBoxLayout(group)

        method_form = QFormLayout()
        self.decomp_combo = QComboBox()
        self.decomp_combo.addItems(["EMD", "EEMD", "VMD"])
        method_form.addRow("Method:", self.decomp_combo)
        layout.addLayout(method_form)

        # Stacked parameter widgets per decomposition method
        self.decomp_stack = QStackedWidget()

        # --- EMD Params ---
        emd_widget = QWidget()
        emd_form = QFormLayout(emd_widget)
        self.emd_max_imf = QSpinBox()
        self.emd_max_imf.setRange(-1, 50)
        self.emd_max_imf.setValue(-1)
        self.emd_max_imf.setToolTip("-1 extracts all possible IMFs")
        self.emd_spline = QComboBox()
        self.emd_spline.addItems(["cubic", "akima", "pchip", "linear"])
        self.emd_nbsym = QSpinBox()
        self.emd_nbsym.setRange(1, 20)
        self.emd_nbsym.setValue(2)
        self.emd_fixe_h = QSpinBox()
        self.emd_fixe_h.setRange(0, 100)
        self.emd_fixe_h.setValue(0)
        emd_form.addRow("max_imf (-1=all):", self.emd_max_imf)
        emd_form.addRow("spline_kind:", self.emd_spline)
        emd_form.addRow("nbsym:", self.emd_nbsym)
        emd_form.addRow("FIXE_H:", self.emd_fixe_h)
        self.decomp_stack.addWidget(emd_widget)

        # --- EEMD Params ---
        eemd_widget = QWidget()
        eemd_form = QFormLayout(eemd_widget)
        self.eemd_trials = QSpinBox()
        self.eemd_trials.setRange(2, 2000)
        self.eemd_trials.setValue(50)
        self.eemd_noise = QDoubleSpinBox()
        self.eemd_noise.setDecimals(4)
        self.eemd_noise.setRange(0.0001, 2.0)
        self.eemd_noise.setSingleStep(0.01)
        self.eemd_noise.setValue(0.05)
        self.eemd_max_imf = QSpinBox()
        self.eemd_max_imf.setRange(-1, 50)
        self.eemd_max_imf.setValue(-1)
        self.eemd_spline = QComboBox()
        self.eemd_spline.addItems(["cubic", "akima", "pchip", "linear"])
        self.eemd_parallel = QCheckBox("Enable Parallel")
        eemd_form.addRow("trials:", self.eemd_trials)
        eemd_form.addRow("noise_width:", self.eemd_noise)
        eemd_form.addRow("max_imf (-1=all):", self.eemd_max_imf)
        eemd_form.addRow("spline_kind:", self.eemd_spline)
        eemd_form.addRow("", self.eemd_parallel)
        self.decomp_stack.addWidget(eemd_widget)

        # --- VMD Params ---
        vmd_widget = QWidget()
        vmd_form = QFormLayout(vmd_widget)
        self.vmd_k = QSpinBox()
        self.vmd_k.setRange(2, 30)
        self.vmd_k.setValue(5)
        self.vmd_alpha = QDoubleSpinBox()
        self.vmd_alpha.setRange(10.0, 50000.0)
        self.vmd_alpha.setSingleStep(100.0)
        self.vmd_alpha.setValue(2000.0)
        self.vmd_tau = QDoubleSpinBox()
        self.vmd_tau.setDecimals(3)
        self.vmd_tau.setRange(0.0, 5.0)
        self.vmd_tau.setSingleStep(0.05)
        self.vmd_tau.setValue(0.0)
        self.vmd_dc = QCheckBox("Keep 1st mode at DC")
        self.vmd_init = QComboBox()
        self.vmd_init.addItems(["1 (Uniform)", "0 (Zero)", "2 (Random)"])
        self.vmd_tol = QDoubleSpinBox()
        self.vmd_tol.setDecimals(9)
        self.vmd_tol.setRange(1e-9, 1e-2)
        self.vmd_tol.setValue(1e-7)
        vmd_form.addRow("K (modes):", self.vmd_k)
        vmd_form.addRow("alpha:", self.vmd_alpha)
        vmd_form.addRow("tau:", self.vmd_tau)
        vmd_form.addRow("init:", self.vmd_init)
        vmd_form.addRow("tol:", self.vmd_tol)
        vmd_form.addRow("", self.vmd_dc)
        self.decomp_stack.addWidget(vmd_widget)

        self.decomp_combo.currentIndexChanged.connect(self.decomp_stack.setCurrentIndex)
        layout.addWidget(self.decomp_stack)

        self.btn_decompose = QPushButton("Run Decomposition")
        self.btn_decompose.setStyleSheet("font-weight: bold; padding: 6px;")
        self.btn_decompose.clicked.connect(self._run_decomposition)
        layout.addWidget(self.btn_decompose)

        return group

    def _build_imf_selection_group(self) -> QGroupBox:
        group = QGroupBox("3. Select IMFs for Spectrum")
        layout = QVBoxLayout(group)

        btn_row = QHBoxLayout()
        btn_all = QPushButton("Select All")
        btn_none = QPushButton("Clear All")
        btn_all.clicked.connect(lambda: self._toggle_all_imfs(True))
        btn_none.clicked.connect(lambda: self._toggle_all_imfs(False))
        btn_row.addWidget(btn_all)
        btn_row.addWidget(btn_none)
        layout.addLayout(btn_row)

        self.imf_scroll = QScrollArea()
        self.imf_scroll.setWidgetResizable(True)
        self.imf_scroll.setMaximumHeight(140)
        self.imf_checkbox_container = QWidget()
        self.imf_checkbox_layout = QVBoxLayout(self.imf_checkbox_container)
        self.imf_checkbox_layout.setContentsMargins(4, 4, 4, 4)
        self.imf_checkbox_layout.addWidget(QLabel("Run decomposition to list IMFs."))
        self.imf_scroll.setWidget(self.imf_checkbox_container)
        layout.addWidget(self.imf_scroll)

        return group

    def _build_spectrum_group(self) -> QGroupBox:
        group = QGroupBox("4. Time-Frequency Spectrum")
        layout = QVBoxLayout(group)

        method_form = QFormLayout()
        self.spec_combo = QComboBox()
        self.spec_combo.addItems(["Hilbert", "Wavelet"])
        method_form.addRow("Spectrum Method:", self.spec_combo)
        layout.addLayout(method_form)

        # Stacked parameter widgets per spectrum method
        self.spec_stack = QStackedWidget()

        # --- Hilbert Params ---
        hilb_widget = QWidget()
        hilb_form = QFormLayout(hilb_widget)
        self.hilb_bins = QSpinBox()
        self.hilb_bins.setRange(32, 2048)
        self.hilb_bins.setValue(256)
        self.hilb_fmin = QDoubleSpinBox()
        self.hilb_fmin.setRange(0.0, 500.0)
        self.hilb_fmin.setValue(0.0)
        self.hilb_fmax = QDoubleSpinBox()
        self.hilb_fmax.setRange(0.1, 5000.0)
        self.hilb_fmax.setValue(15.0)
        self.hilb_sigma = QDoubleSpinBox()
        self.hilb_sigma.setRange(0.0, 20.0)
        self.hilb_sigma.setSingleStep(0.5)
        self.hilb_sigma.setValue(1.5)
        self.hilb_clip = QComboBox()
        self.hilb_clip.addItems(["drop", "clamp"])
        hilb_form.addRow("freq_bins:", self.hilb_bins)
        hilb_form.addRow("f_min (Hz):", self.hilb_fmin)
        hilb_form.addRow("f_max (Hz):", self.hilb_fmax)
        hilb_form.addRow("smooth_sigma:", self.hilb_sigma)
        hilb_form.addRow("freq_clip:", self.hilb_clip)
        self.spec_stack.addWidget(hilb_widget)

        # --- Wavelet Params ---
        wav_widget = QWidget()
        wav_form = QFormLayout(wav_widget)
        self.wav_name = QComboBox()
        self.wav_name.setEditable(True)
        self.wav_name.addItems(["cmor1.5-1.0", "cmor2.0-1.0", "morl", "mexh", "cgau5"])
        self.wav_bins = QSpinBox()
        self.wav_bins.setRange(16, 1024)
        self.wav_bins.setValue(128)
        self.wav_fmin = QDoubleSpinBox()
        self.wav_fmin.setDecimals(2)
        self.wav_fmin.setRange(0.05, 500.0)
        self.wav_fmin.setValue(0.5)
        self.wav_fmax = QDoubleSpinBox()
        self.wav_fmax.setRange(0.1, 5000.0)
        self.wav_fmax.setValue(15.0)
        self.wav_spacing = QComboBox()
        self.wav_spacing.addItems(["linear", "log"])
        self.wav_method = QComboBox()
        self.wav_method.addItems(["conv", "fft"])
        self.wav_norm = QCheckBox("Normalize Scales")
        self.wav_norm.setChecked(True)
        wav_form.addRow("wavelet:", self.wav_name)
        wav_form.addRow("freq_bins:", self.wav_bins)
        wav_form.addRow("f_min (Hz):", self.wav_fmin)
        wav_form.addRow("f_max (Hz):", self.wav_fmax)
        wav_form.addRow("scale_spacing:", self.wav_spacing)
        wav_form.addRow("cwt_method:", self.wav_method)
        wav_form.addRow("", self.wav_norm)
        self.spec_stack.addWidget(wav_widget)

        self.spec_combo.currentIndexChanged.connect(self.spec_stack.setCurrentIndex)
        layout.addWidget(self.spec_stack)

        # Display options
        disp_form = QFormLayout()
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(["turbo", "viridis", "inferno", "plasma", "jet"])
        self.log_scale_cb = QCheckBox("Log Power Scale (dB)")
        disp_form.addRow("Colormap:", self.cmap_combo)
        disp_form.addRow("", self.log_scale_cb)
        layout.addLayout(disp_form)

        self.btn_spectrum = QPushButton("Sketch Time-Frequency Spectrum")
        self.btn_spectrum.setStyleSheet("font-weight: bold; padding: 6px;")
        self.btn_spectrum.clicked.connect(self._run_spectrum)
        layout.addWidget(self.btn_spectrum)

        return group

    # -------------------------------------------------------------------------
    # Data Loading Logic
    # -------------------------------------------------------------------------
    def _select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder with JSON Files")
        if not folder:
            return
        self.current_folder = folder
        self.folder_edit.setText(folder)
        self.file_list.clear()

        json_files = sorted(
            f for f in os.listdir(folder) if f.lower().endswith(".json")
        )
        if not json_files:
            QMessageBox.information(self, "No Files", "No .json files found in this folder.")
            return

        self.file_list.addItems(json_files)
        self.file_list.setCurrentRow(0)

    def _load_selected_json(self, filename: str):
        if not filename or not self.current_folder:
            return
        filepath = os.path.join(self.current_folder, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

            if "Syn_PPG" not in data:
                raise KeyError("Key 'Syn_PPG' was not found in the JSON file.")

            self.ppg_signal = np.asarray(data["Syn_PPG"], dtype=float).flatten()
            if self.ppg_signal.size == 0:
                raise ValueError("'Syn_PPG' array is empty.")

            # Automatically update fs if present in JSON metadata
            for fs_key in ("fs", "sampling_rate", "Fs", "sample_rate"):
                if fs_key in data and isinstance(data[fs_key], (int, float)):
                    self.fs_spin.setValue(float(data[fs_key]))
                    break

            # Reset previous decomposition & spectrum results
            self.imfs = None
            self.tf_data = None
            self._clear_imf_checkboxes()
            self._update_plots()

        except Exception as exc:
            QMessageBox.critical(self, "JSON Load Error", f"Failed to load {filename}:\n{exc}")

    def _on_fs_changed(self):
        if self.ppg_signal is not None:
            self._update_plots()

    # -------------------------------------------------------------------------
    # Decomposition Logic
    # -------------------------------------------------------------------------
    def _collect_decomp_kwargs(self) -> tuple[str, Dict[str, Any]]:
        method = self.decomp_combo.currentText().lower()
        if method == "emd":
            return method, {
                "max_imf": self.emd_max_imf.value(),
                "spline_kind": self.emd_spline.currentText(),
                "nbsym": self.emd_nbsym.value(),
                "FIXE_H": self.emd_fixe_h.value(),
            }
        if method == "eemd":
            return method, {
                "trials": self.eemd_trials.value(),
                "noise_width": self.eemd_noise.value(),
                "max_imf": self.eemd_max_imf.value(),
                "spline_kind": self.eemd_spline.currentText(),
                "parallel": self.eemd_parallel.isChecked(),
            }
        if method == "vmd":
            init_val = int(self.vmd_init.currentText().split()[0])
            return method, {
                "K": self.vmd_k.value(),
                "alpha": self.vmd_alpha.value(),
                "tau": self.vmd_tau.value(),
                "DC": int(self.vmd_dc.isChecked()),
                "init": init_val,
                "tol": self.vmd_tol.value(),
            }
        raise ValueError(f"Unknown decomposition method: {method}")

    def _run_decomposition(self):
        if self.ppg_signal is None:
            QMessageBox.warning(self, "No Signal", "Please load a JSON file containing 'Syn_PPG' first.")
            return

        method, kwargs = self._collect_decomp_kwargs()
        self.btn_decompose.setEnabled(False)
        self.btn_decompose.setText("Decomposing...")

        self._decomp_worker = DecomposeWorker(self.ppg_signal, method, kwargs)
        self._decomp_worker.finished.connect(self._on_decompose_finished)
        self._decomp_worker.error.connect(self._on_decompose_error)
        self._decomp_worker.start()

    def _on_decompose_finished(self, imfs: np.ndarray):
        self.btn_decompose.setEnabled(True)
        self.btn_decompose.setText("Run Decomposition")

        self.imfs = imfs
        self._populate_imf_checkboxes(len(imfs))
        # Automatically trigger spectrum calculation with all IMFs selected
        self._run_spectrum()

    def _on_decompose_error(self, err_msg: str):
        self.btn_decompose.setEnabled(True)
        self.btn_decompose.setText("Run Decomposition")
        QMessageBox.critical(self, "Decomposition Error", err_msg)

    # -------------------------------------------------------------------------
    # IMF Checkbox Management
    # -------------------------------------------------------------------------
    def _clear_imf_checkboxes(self):
        self.imf_checkboxes.clear()
        while self.imf_checkbox_layout.count():
            item = self.imf_checkbox_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _populate_imf_checkboxes(self, count: int):
        self._clear_imf_checkboxes()
        for i in range(count):
            cb = QCheckBox(f"IMF {i + 1}")
            cb.setChecked(True)
            cb.stateChanged.connect(self._on_imf_selection_changed)
            self.imf_checkbox_layout.addWidget(cb)
            self.imf_checkboxes.append(cb)
        self.imf_checkbox_layout.addStretch()

    def _toggle_all_imfs(self, state: bool):
        for cb in self.imf_checkboxes:
            cb.blockSignals(True)
            cb.setChecked(state)
            cb.blockSignals(False)
        self._on_imf_selection_changed()

    def _get_selected_imf_indices(self) -> List[int]:
        return [i for i, cb in enumerate(self.imf_checkboxes) if cb.isChecked()]

    def _on_imf_selection_changed(self):
        if self.imfs is None:
            return
        selected = self._get_selected_imf_indices()
        if not selected:
            self.tf_data = None
            self._update_plots()
            return
        self._run_spectrum()

    # -------------------------------------------------------------------------
    # Time-Frequency Spectrum Logic
    # -------------------------------------------------------------------------
    def _collect_spectrum_kwargs(self) -> tuple[str, Dict[str, Any]]:
        method = self.spec_combo.currentText().lower()
        if method == "hilbert":
            sigma_val = self.hilb_sigma.value()
            return method, {
                "freq_bins": self.hilb_bins.value(),
                "f_min": self.hilb_fmin.value(),
                "f_max": self.hilb_fmax.value(),
                "smooth_sigma": sigma_val if sigma_val > 0 else None,
                "freq_clip": self.hilb_clip.currentText(),
            }
        if method == "wavelet":
            return method, {
                "wavelet": self.wav_name.currentText().strip(),
                "freq_bins": self.wav_bins.value(),
                "f_min": self.wav_fmin.value(),
                "f_max": self.wav_fmax.value(),
                "scale_spacing": self.wav_spacing.currentText(),
                "cwt_method": self.wav_method.currentText(),
                "normalize_scales": self.wav_norm.isChecked(),
            }
        raise ValueError(f"Unknown spectrum method: {method}")

    def _run_spectrum(self):
        if self.imfs is None:
            QMessageBox.warning(self, "No IMFs", "Please run decomposition before computing the spectrum.")
            return

        selected = self._get_selected_imf_indices()
        if not selected:
            QMessageBox.warning(self, "No IMFs Selected", "Check at least one IMF to compute the spectrum.")
            return

        active_imfs = self.imfs[selected]
        fs = self.fs_spin.value()
        method, kwargs = self._collect_spectrum_kwargs()

        self.btn_spectrum.setEnabled(False)
        self.btn_spectrum.setText("Computing Spectrum...")

        self._spec_worker = SpectrumWorker(active_imfs, fs, method, kwargs)
        self._spec_worker.finished.connect(self._on_spectrum_finished)
        self._spec_worker.error.connect(self._on_spectrum_error)
        self._spec_worker.start()

    def _on_spectrum_finished(self, t: np.ndarray, freqs: np.ndarray, power: np.ndarray):
        self.btn_spectrum.setEnabled(True)
        self.btn_spectrum.setText("Sketch Time-Frequency Spectrum")
        self.tf_data = (t, freqs, power)
        self._update_plots()

    def _on_spectrum_error(self, err_msg: str):
        self.btn_spectrum.setEnabled(True)
        self.btn_spectrum.setText("Sketch Time-Frequency Spectrum")
        QMessageBox.critical(self, "Spectrum Error", err_msg)

    # -------------------------------------------------------------------------
    # Plotting & Visualization
    # -------------------------------------------------------------------------
    def _draw_empty_canvas(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(
            0.5,
            0.5,
            "Select a folder and load a JSON file containing 'Syn_PPG'",
            ha="center",
            va="center",
            fontsize=12,
            color="gray",
        )
        ax.axis("off")
        self.canvas.draw()

    def _update_plots(self):
        if self.ppg_signal is None:
            self._draw_empty_canvas()
            return

        self.figure.clear()
        fs = self.fs_spin.value()
        t_sig = np.arange(len(self.ppg_signal)) / fs

        num_imfs = len(self.imfs) if self.imfs is not None else 0
        has_spec = self.tf_data is not None

        # Calculate subplot rows: 1 (PPG) + N (IMFs) + 1 (Spectrum if available)
        total_rows = 1 + num_imfs + (1 if has_spec else 0)
        height_ratios = [1.2] + [0.75] * num_imfs + ([2.4] if has_spec else [])

        axes = self.figure.subplots(
            total_rows,
            1,
            sharex=True,
            gridspec_kw={"height_ratios": height_ratios},
        )
        if total_rows == 1:
            axes = [axes]

        # 1. Raw Syn_PPG Signal
        axes[0].plot(t_sig, self.ppg_signal, color="black", linewidth=1.0)
        axes[0].set_ylabel("Syn_PPG")
        axes[0].set_title(
            f"File: {self.file_list.currentItem().text() if self.file_list.currentItem() else ''}",
            fontweight="bold",
        )
        axes[0].grid(True, alpha=0.3)

        # 2. Decomposed IMFs
        selected_indices = set(self._get_selected_imf_indices())
        for i in range(num_imfs):
            ax_imf = axes[i + 1]
            is_active = i in selected_indices
            color = "tab:blue" if is_active else "tab:gray"
            alpha = 1.0 if is_active else 0.4
            ax_imf.plot(t_sig, self.imfs[i], color=color, alpha=alpha, linewidth=0.9)
            ax_imf.set_ylabel(f"IMF {i + 1}")
            ax_imf.grid(True, alpha=0.3)

        # 3. Time-Frequency Spectrum
        if has_spec:
            t_tf, freqs, power = self.tf_data
            ax_spec = axes[-1]
            use_log = self.log_scale_cb.isChecked()
            plot_power = 10.0 * np.log10(power + 1e-12) if use_log else power
            cbar_label = "Power (dB)" if use_log else "Energy / Amp²"

            mesh = ax_spec.pcolormesh(
                t_tf,
                freqs,
                plot_power,
                shading="auto",
                cmap=self.cmap_combo.currentText(),
            )
            ax_spec.set_ylabel("Frequency (Hz)")
            ax_spec.set_xlabel("Time (s)")
            cbar = self.figure.colorbar(mesh, ax=ax_spec, pad=0.015, aspect=25)
            cbar.set_label(cbar_label)

        axes[-1].set_xlabel("Time (s)")
        self.figure.tight_layout()
        self.canvas.draw()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PPGAnalyzerGUI()
    window.show()
    sys.exit(app.exec_())