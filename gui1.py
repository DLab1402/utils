import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons

from spectrum import (
    compute_hilbert_spectrum,
    compute_wavelet_spectrum,
    decompose_signal,
)

# ==============================================================================
# 1. CONFIGURATION: Update your folder path, sampling rate, and labels here
# ==============================================================================
DATA_FOLDER = Path("/mnt/my_volume/my_data/paperdata")  # <-- CHANGE THIS to your folder path
ITEMS_PER_PAGE = 12       # Number of files shown per page
PPG_FS = 60.0             # Sampling frequency (Hz) of Syn_PPG (overridden if JSON has "fs")

LABEL_NAMES = {
    0: "Normal",
    1: "AR",
    2: "PAC",
    3: "PVC",
    4: "PAC-nhip-doi",
    5: "PAC-cap-doi",
    6: "PVC-nhip-doi",
    7: "PVC-cap-doi",
    8: "Block-AV-do-1",
    9: "Block-AV-do-2-mobitz-1",
    10: "Block-AV-do-2-mobitz-2",
    11: "Block-AV-do-3",
    12: "Noise",
    13: "Orther",
}

LABEL_COLORS = {
    1: "#e6194b", 2: "#2ca02c", 3: "#e6ab02", 4: "#377eb8",
    5: "#ff7f00", 6: "#984ea3", 7: "#00ced1", 8: "#f781bf",
    9: "#80b1d3", 10: "#fb8072", 11: "#008080", 12: "#bc80bd",
    13: "#a65628", 14: "#800000",
}

# Optional default parameters for decomposition and spectrum computation
DECOMP_PARAMS = {
    "EMD": {"max_imf": 5, "spline_kind": "akima"},
    "EEMD": {"trials": 30, "noise_width": 0.05, "max_imf": 5, "spline_kind": "akima"},
    "VMD": {"K": 4, "alpha": 1500.0},
}

SPECTRUM_PARAMS = {
    "Hilbert": {"f_min": 0.5, "f_max": 12.0, "freq_bins": 200, "smooth_sigma": (1.2, 1.5)},
    "Wavelet": {"f_min": 0.5, "f_max": 12.0, "freq_bins": 128, "wavelet": "cmor1.5-1.0", "cwt_method": "fft"},
}


# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================
def normalize_0_to_1(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return arr
    min_val, max_val = np.min(arr), np.max(arr)
    if max_val - min_val == 0:
        return np.zeros_like(arr)
    return (arr - min_val) / (max_val - min_val)


def find_contiguous_regions(labels):
    labels = np.asarray(labels)
    if len(labels) == 0:
        return []
    change_indices = np.where(np.diff(labels) != 0)[0] + 1
    split_indices = np.concatenate(([0], change_indices, [len(labels)]))
    regions = []
    for i in range(len(split_indices) - 1):
        start = split_indices[i]
        end = split_indices[i + 1] - 1
        val = int(labels[start])
        regions.append((start, end, val))
    return regions


class MatplotlibDropdown:
    """Lightweight interactive dropdown selector built with Matplotlib axes."""

    def __init__(self, fig, rect, options, initial_index=0, label="", on_change=None):
        self.fig = fig
        self.rect = rect  # [left, bottom, width, height]
        self.options = list(options)
        self.selected_idx = initial_index
        self.on_change = on_change
        self.is_open = False

        # Header / closed box axes
        self.ax_box = fig.add_axes(rect, facecolor="#ffffff", zorder=20)
        if label:
            self.ax_box.set_title(label, fontsize=9, fontweight="bold", loc="left", color="#1e293b", pad=3)

        # Menu list axes (expands downward when clicked)
        item_h = rect[3] * len(self.options)
        menu_rect = [rect[0], rect[1] - item_h, rect[2], item_h]
        self.ax_menu = fig.add_axes(menu_rect, facecolor="#ffffff", zorder=30)
        self.ax_menu.set_visible(False)

        self.menu_hitboxes = []
        self._draw_box()
        self._draw_menu()

        self.cid_click = fig.canvas.mpl_connect("button_press_event", self._on_click)

    @property
    def value(self):
        return self.options[self.selected_idx]

    def _draw_box(self):
        self.ax_box.clear()
        self.ax_box.set_xticks([])
        self.ax_box.set_yticks([])
        self.ax_box.set_xlim(0, 1)
        self.ax_box.set_ylim(0, 1)
        for spine in self.ax_box.spines.values():
            spine.set_edgecolor("#94a3b8")
            spine.set_linewidth(1.0)

        arrow = "▲" if self.is_open else "▼"
        self.ax_box.text(0.06, 0.5, self.value, va="center", ha="left", fontsize=9, fontweight="bold", color="#0f172a")
        self.ax_box.text(0.94, 0.5, arrow, va="center", ha="right", fontsize=8, color="#475569")

    def _draw_menu(self):
        self.ax_menu.clear()
        self.ax_menu.set_xticks([])
        self.ax_menu.set_yticks([])
        n = len(self.options)
        self.ax_menu.set_xlim(0, 1)
        self.ax_menu.set_ylim(0, n)
        for spine in self.ax_menu.spines.values():
            spine.set_edgecolor("#2563eb")
            spine.set_linewidth(1.0)

        self.menu_hitboxes = []
        for i, opt in enumerate(self.options):
            y_top = n - i
            y_bot = y_top - 1
            is_sel = (i == self.selected_idx)
            bg = "#2563eb" if is_sel else "#ffffff"
            fg = "#ffffff" if is_sel else "#1e293b"
            self.ax_menu.axhspan(y_bot, y_top, color=bg)
            self.ax_menu.axhline(y_bot, color="#e2e8f0", linewidth=0.5)
            self.ax_menu.text(0.06, (y_top + y_bot) / 2.0, opt, va="center", ha="left", fontsize=9, color=fg)
            self.menu_hitboxes.append((y_bot, y_top, i))

    def set_open(self, state: bool):
        self.is_open = state
        self.ax_menu.set_visible(state)
        self._draw_box()
        if state:
            self._draw_menu()
        self.fig.canvas.draw_idle()

    def _on_click(self, event):
        if event.inaxes == self.ax_box:
            self.set_open(not self.is_open)
            return

        if self.is_open and event.inaxes == self.ax_menu and event.ydata is not None:
            for y_bot, y_top, idx in self.menu_hitboxes:
                if y_bot <= event.ydata <= y_top:
                    changed = idx != self.selected_idx
                    self.selected_idx = idx
                    self.set_open(False)
                    if changed and self.on_change:
                        self.on_change(self.value)
                    return

        if self.is_open:
            self.set_open(False)


# ==============================================================================
# 3. MODERN MATPLOTLIB SIGNAL & SPECTRUM VIEWER GUI
# ==============================================================================
class SignalViewerGUI:
    def __init__(self, folder_path):
        self.folder = Path(folder_path)
        self.json_files = sorted(list(self.folder.glob("*.json")))

        if not self.json_files:
            raise FileNotFoundError(f"No .json files found in '{self.folder.resolve()}'")

        self.selected_idx = 0
        self.page_start = 0

        # Visibility toggles
        self.show_ecg = True
        self.show_ppg = True
        self.show_label = True
        self.show_spectrum = True

        # Active decomposition & spectrum methods
        self.decomp_method = "EMD"
        self.spectrum_method = "Hilbert"

        # Caches to avoid recomputing IMFs/spectrum when toggling layers
        self._imf_cache = {}
        self._spec_cache = {}

        # Global styling
        plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
        plt.rcParams["axes.edgecolor"] = "#cccccc"
        plt.rcParams["axes.linewidth"] = 0.8

        self.fig = plt.figure(figsize=(15.5, 8.2), facecolor="#f4f6f9")
        self.fig.canvas.manager.set_window_title("ECG / PPG & Time-Frequency Spectrum Inspector")

        # --- LEFT SIDEBAR: File List Panel ---
        self.ax_files = self.fig.add_axes([0.015, 0.45, 0.17, 0.48], facecolor="#ffffff")
        self.ax_files.set_xticks([])
        self.ax_files.set_yticks([])

        # Pagination Buttons (Prev / Next)
        self.ax_prev = self.fig.add_axes([0.015, 0.398, 0.08, 0.038])
        self.ax_next = self.fig.add_axes([0.105, 0.398, 0.08, 0.038])
        self.btn_prev = Button(self.ax_prev, "◀ Prev", color="#ffffff", hovercolor="#e2e8f0")
        self.btn_next = Button(self.ax_next, "Next ▶", color="#ffffff", hovercolor="#e2e8f0")
        self.btn_prev.label.set_fontsize(9)
        self.btn_next.label.set_fontsize(9)
        self.btn_prev.on_clicked(self.prev_page)
        self.btn_next.on_clicked(self.next_page)

        # --- LEFT SIDEBAR: Display Checkboxes ---
        self.ax_checks = self.fig.add_axes([0.015, 0.20, 0.17, 0.165], facecolor="#ffffff")
        self.ax_checks.set_title("Display Layers", fontsize=9.5, fontweight="bold", loc="left", color="#1e293b", pad=5)
        self.check_buttons = CheckButtons(
            self.ax_checks,
            labels=["Syn_ECG (Top)", "Syn_PPG (Bottom)", "Syn_Label (Overlay)", "PPG Spectrum"],
            actives=[self.show_ecg, self.show_ppg, self.show_label, self.show_spectrum],
        )
        for lbl in self.check_buttons.labels:
            lbl.set_fontsize(9)
            lbl.set_color("#1e293b")
        self.check_buttons.on_clicked(self.on_checkbox_toggled)

        # --- LEFT SIDEBAR: Dropdowns for Decomposition & Spectrum Method ---
        self.dd_decomp = MatplotlibDropdown(
            self.fig,
            rect=[0.015, 0.125, 0.17, 0.036],
            options=["EMD", "EEMD", "VMD"],
            initial_index=0,
            label="Decomposition (PPG → IMFs)",
            on_change=self.on_decomp_changed,
        )

        self.dd_spectrum = MatplotlibDropdown(
            self.fig,
            rect=[0.015, 0.045, 0.17, 0.036],
            options=["Hilbert", "Wavelet"],
            initial_index=0,
            label="Spectrum Method",
            on_change=self.on_spectrum_changed,
        )

        # --- MAIN PLOT AREAS (Right Side) ---
        self.ax_main = self.fig.add_axes([0.255, 0.43, 0.72, 0.50], facecolor="#ffffff")
        self.ax_spec = self.fig.add_axes([0.255, 0.08, 0.72, 0.30], facecolor="#ffffff", sharex=self.ax_main)
        self.cbar = None

        # Connect mouse click, scroll wheel, and arrow keys
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.draw_file_list()
        self.load_and_plot()
        plt.show()

    # --------------------------------------------------------------------------
    # File List Rendering & Navigation
    # --------------------------------------------------------------------------
    def draw_file_list(self):
        self.ax_files.clear()
        self.ax_files.set_xticks([])
        self.ax_files.set_yticks([])
        self.ax_files.set_xlim(0, 1)
        self.ax_files.set_ylim(0, ITEMS_PER_PAGE)

        total = len(self.json_files)
        end_idx = min(self.page_start + ITEMS_PER_PAGE, total)
        self.ax_files.set_title(
            f"Files ({self.page_start + 1}–{end_idx} of {total})",
            fontsize=9.5, fontweight="bold", loc="left", color="#1e293b", pad=5
        )

        self.row_hitboxes = []

        for row, file_idx in enumerate(range(self.page_start, end_idx)):
            y_top = ITEMS_PER_PAGE - row
            y_bot = y_top - 1
            is_selected = (file_idx == self.selected_idx)

            bg_color = "#2563eb" if is_selected else ("#f8fafc" if row % 2 == 1 else "#ffffff")
            txt_color = "#ffffff" if is_selected else "#1e293b"
            weight = "bold" if is_selected else "normal"

            self.ax_files.axhspan(y_bot, y_top, color=bg_color)
            self.ax_files.axhline(y_bot, color="#e2e8f0", linewidth=0.5)

            clean_name = self.json_files[file_idx].stem
            self.ax_files.text(
                0.06, (y_top + y_bot) / 2.0, clean_name,
                va="center", ha="left", fontsize=9,
                color=txt_color, fontweight=weight
            )
            self.row_hitboxes.append((y_bot, y_top, file_idx))

        self.fig.canvas.draw_idle()

    def select_file(self, new_idx):
        new_idx = max(0, min(len(self.json_files) - 1, new_idx))
        if new_idx == self.selected_idx:
            return
        self.selected_idx = new_idx

        if self.selected_idx < self.page_start:
            self.page_start = (self.selected_idx // ITEMS_PER_PAGE) * ITEMS_PER_PAGE
        elif self.selected_idx >= self.page_start + ITEMS_PER_PAGE:
            self.page_start = (self.selected_idx // ITEMS_PER_PAGE) * ITEMS_PER_PAGE

        self.draw_file_list()
        self.load_and_plot()

    def on_click(self, event):
        if event.inaxes == self.ax_files and event.ydata is not None:
            for y_bot, y_top, file_idx in self.row_hitboxes:
                if y_bot <= event.ydata <= y_top:
                    self.select_file(file_idx)
                    break

    def on_scroll(self, event):
        if event.inaxes == self.ax_files:
            step = -3 if event.button == "up" else 3
            max_start = max(0, len(self.json_files) - ITEMS_PER_PAGE)
            self.page_start = max(0, min(max_start, self.page_start + step))
            self.draw_file_list()

    def on_key(self, event):
        if event.key == "down":
            self.select_file(self.selected_idx + 1)
        elif event.key == "up":
            self.select_file(self.selected_idx - 1)

    def prev_page(self, _event):
        self.page_start = max(0, self.page_start - ITEMS_PER_PAGE)
        self.draw_file_list()

    def next_page(self, _event):
        if self.page_start + ITEMS_PER_PAGE < len(self.json_files):
            self.page_start += ITEMS_PER_PAGE
            self.draw_file_list()

    # --------------------------------------------------------------------------
    # Widget Callbacks
    # --------------------------------------------------------------------------
    def on_checkbox_toggled(self, label):
        if "Syn_ECG" in label:
            self.show_ecg = not self.show_ecg
        elif "Syn_PPG" in label:
            self.show_ppg = not self.show_ppg
        elif "Syn_Label" in label:
            self.show_label = not self.show_label
        elif "PPG Spectrum" in label:
            self.show_spectrum = not self.show_spectrum
        self.redraw_plot()

    def on_decomp_changed(self, new_method):
        self.decomp_method = new_method
        if self.show_spectrum:
            self.redraw_plot()

    def on_spectrum_changed(self, new_method):
        self.spectrum_method = new_method
        if self.show_spectrum:
            self.redraw_plot()

    # --------------------------------------------------------------------------
    # PPG Decomposition & Time-Frequency Spectrum Computation (Cached)
    # --------------------------------------------------------------------------
    def get_ppg_spectrum(self):
        if len(self.ppg_raw) == 0:
            return None, None

        imf_key = (self.selected_idx, self.decomp_method)
        if imf_key not in self._imf_cache:
            # Zero-mean PPG before decomposition for clean IMF extraction
            ppg_centered = self.ppg_raw - np.mean(self.ppg_raw)
            d_kwargs = DECOMP_PARAMS.get(self.decomp_method, {})
            self._imf_cache[imf_key] = decompose_signal(
                ppg_centered, method=self.decomp_method.lower(), **d_kwargs
            )

        imfs = self._imf_cache[imf_key]

        spec_key = (self.selected_idx, self.decomp_method, self.spectrum_method)
        if spec_key not in self._spec_cache:
            s_kwargs = SPECTRUM_PARAMS.get(self.spectrum_method, {})
            if self.spectrum_method == "Hilbert":
                _, freqs, power = compute_hilbert_spectrum(imfs, fs=self.fs, **s_kwargs)
            else:
                reconstructed = np.sum(imfs, axis=0)
                _, freqs, power = compute_wavelet_spectrum(reconstructed, fs=self.fs, **s_kwargs)
            self._spec_cache[spec_key] = (freqs, power)

        return self._spec_cache[spec_key]

    # --------------------------------------------------------------------------
    # Signal & Spectrum Plotting
    # --------------------------------------------------------------------------
    def load_and_plot(self):
        filepath = self.json_files[self.selected_idx]
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.ppg_raw = np.asarray(data.get("Syn_PPG", []), dtype=float)
        self.ppg_norm = normalize_0_to_1(self.ppg_raw)
        self.ecg_norm = normalize_0_to_1(data.get("Syn_ECG", []))
        self.labels = np.asarray(data.get("Syn_Label", []), dtype=int)
        self.fs = float(data.get("fs", data.get("sampling_rate", PPG_FS)))
        self.x = np.arange(len(self.ppg_norm))

        self.redraw_plot()

    def redraw_plot(self):
        # Adjust layout depending on whether PPG Spectrum panel is visible
        if self.show_spectrum:
            self.ax_main.set_position([0.255, 0.44, 0.675, 0.49])
            self.ax_spec.set_visible(True)
            self.ax_spec.set_position([0.255, 0.08, 0.675, 0.30])
        else:
            self.ax_main.set_position([0.255, 0.09, 0.72, 0.84])
            self.ax_spec.set_visible(False)
            if self.cbar is not None:
                self.cbar.ax.set_visible(False)

        self.ax_main.clear()
        ecg_offset = 1.25

        # 1. Plot Syn_PPG (Bottom)
        if self.show_ppg and len(self.ppg_norm) > 0:
            self.ax_main.plot(self.x, self.ppg_norm, color="#0284c7", linewidth=1.25)

        # 2. Plot Syn_ECG (Stacked on Top)
        if self.show_ecg and len(self.ecg_norm) > 0:
            self.ax_main.plot(self.x, self.ecg_norm + ecg_offset, color="#dc2626", linewidth=1.25)

        # 3. Plot Syn_Label Overlay with Anti-Overlap Staggering
        if self.show_label and len(self.labels) > 0:
            regions = find_contiguous_regions(self.labels)
            last_label_x = -99999
            tier = 0

            for start, end, val in regions:
                if val == 0:
                    continue

                color = LABEL_COLORS.get(val, "#64748b")
                disease_name = LABEL_NAMES.get(val, f"Label {val}")

                self.ax_main.axvspan(start, end, color=color, alpha=0.22)

                mid_x = (start + end) / 2.0
                if abs(mid_x - last_label_x) < len(self.x) * 0.08:
                    tier = 1 - tier
                else:
                    tier = 0
                last_label_x = mid_x

                badge_y = 2.34 if tier == 0 else 2.52
                self.ax_main.text(
                    mid_x, badge_y, disease_name,
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                    color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=color, alpha=0.45, edgecolor=color, linewidth=0.8)
                )

        # Main Axes Styling
        self.ax_main.set_ylim(-0.12, 2.75)
        self.ax_main.set_xlim(0, max(1, len(self.x) - 1))
        self.ax_main.set_yticks([0.5, 1.75])
        self.ax_main.set_yticklabels(
            ["Syn_PPG\n(Normalized)", "Syn_ECG\n(Normalized)"],
            fontsize=10, fontweight="bold", color="#1e293b"
        )
        self.ax_main.axhline(1.125, color="#94a3b8", linestyle="--", linewidth=0.9, alpha=0.7)

        if not self.show_spectrum:
            self.ax_main.set_xlabel("Sample Index", fontsize=10, fontweight="bold", color="#334155")
            self.ax_main.tick_params(labelbottom=True)
        else:
            self.ax_main.tick_params(labelbottom=False)

        current_stem = self.json_files[self.selected_idx].stem
        self.ax_main.set_title(
            f"Record: {current_stem}   ({self.selected_idx + 1} / {len(self.json_files)})",
            fontsize=12, fontweight="bold", color="#0f172a", pad=10
        )
        self.ax_main.grid(True, axis="x", linestyle=":", color="#cbd5e1", alpha=0.8)
        self.ax_main.spines["top"].set_visible(False)
        self.ax_main.spines["right"].set_visible(False)

        # 4. Plot PPG Time-Frequency Spectrum (Bottom Panel)
        if self.show_spectrum:
            self.ax_spec.clear()
            freqs, power = self.get_ppg_spectrum()
            if freqs is not None and power is not None:
                mesh = self.ax_spec.pcolormesh(
                    self.x, freqs, power, shading="auto", cmap="turbo"
                )
                self.ax_spec.set_ylabel("Freq (Hz)", fontsize=10, fontweight="bold", color="#1e293b")
                self.ax_spec.set_xlabel("Sample Index", fontsize=10, fontweight="bold", color="#334155")
                self.ax_spec.set_title(
                    f"Syn_PPG Spectrum ({self.decomp_method} → {self.spectrum_method})",
                    fontsize=10, fontweight="bold", color="#1e293b", loc="left", pad=4
                )
                self.ax_spec.spines["top"].set_visible(False)
                self.ax_spec.spines["right"].set_visible(False)

                if self.cbar is None:
                    cax = self.fig.add_axes([0.94, 0.08, 0.012, 0.30])
                    self.cbar = self.fig.colorbar(mesh, cax=cax)
                    self.cbar.set_label("Energy", fontsize=9)
                else:
                    self.cbar.ax.set_visible(True)
                    self.cbar.update_normal(mesh)

        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    SignalViewerGUI(DATA_FOLDER)