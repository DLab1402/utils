import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons, Button

# ==============================================================================
# 1. CONFIGURATION: Update your folder path and 14 disease labels here
# ==============================================================================
DATA_FOLDER = Path("/mnt/my_volume/my_data/arrhythmias/paperdata")  # <-- CHANGE THIS to your folder path
ITEMS_PER_PAGE = 15                       # Number of files shown per page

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
    13: "#a65628", 14: "#800000"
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


# ==============================================================================
# 3. MODERN MATPLOTLIB SIGNAL VIEWER GUI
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

        # Global styling
        plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
        plt.rcParams["axes.edgecolor"] = "#cccccc"
        plt.rcParams["axes.linewidth"] = 0.8

        self.fig = plt.figure(figsize=(15, 7.5), facecolor="#f4f6f9")
        self.fig.canvas.manager.set_window_title("ECG / PPG & Disease Label Inspector")

        # --- LEFT SIDEBAR: File List Panel ---
        self.ax_files = self.fig.add_axes([0.015, 0.31, 0.17, 0.62], facecolor="#ffffff")
        self.ax_files.set_xticks([])
        self.ax_files.set_yticks([])

        # Pagination Buttons (Prev / Next)
        self.ax_prev = self.fig.add_axes([0.015, 0.255, 0.08, 0.04])
        self.ax_next = self.fig.add_axes([0.105, 0.255, 0.08, 0.04])
        self.btn_prev = Button(self.ax_prev, "◀ Prev", color="#ffffff", hovercolor="#e2e8f0")
        self.btn_next = Button(self.ax_next, "Next ▶", color="#ffffff", hovercolor="#e2e8f0")
        self.btn_prev.label.set_fontsize(9)
        self.btn_next.label.set_fontsize(9)
        self.btn_prev.on_clicked(self.prev_page)
        self.btn_next.on_clicked(self.next_page)

        # --- LEFT SIDEBAR: Display Checkboxes ---
        self.ax_checks = self.fig.add_axes([0.015, 0.06, 0.17, 0.16], facecolor="#ffffff")
        self.ax_checks.set_title("Display Layers", fontsize=10, fontweight="bold", loc="left", color="#1e293b", pad=6)
        self.check_buttons = CheckButtons(
            self.ax_checks,
            labels=["Syn_ECG (Top)", "Syn_PPG (Bottom)", "Syn_Label (Overlay)"],
            actives=[self.show_ecg, self.show_ppg, self.show_label]
        )
        for lbl in self.check_buttons.labels:
            lbl.set_fontsize(9.5)
            lbl.set_color("#1e293b")
        self.check_buttons.on_clicked(self.on_checkbox_toggled)

        # --- MAIN PLOT AREA (Right Side, with generous margin for Y labels) ---
        self.ax_main = self.fig.add_axes([0.26, 0.09, 0.72, 0.84], facecolor="#ffffff")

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
            fontsize=10, fontweight="bold", loc="left", color="#1e293b", pad=6
        )

        self.row_hitboxes = []  # Stores (y_min, y_max, file_index)

        for row, file_idx in enumerate(range(self.page_start, end_idx)):
            y_top = ITEMS_PER_PAGE - row
            y_bot = y_top - 1
            is_selected = (file_idx == self.selected_idx)

            # Highlight active row
            bg_color = "#2563eb" if is_selected else ("#f8fafc" if row % 2 == 1 else "#ffffff")
            txt_color = "#ffffff" if is_selected else "#1e293b"
            weight = "bold" if is_selected else "normal"

            self.ax_files.axhspan(y_bot, y_top, color=bg_color)
            self.ax_files.axhline(y_bot, color="#e2e8f0", linewidth=0.5)

            # Display ONLY the filename without folder path or .json extension
            clean_name = self.json_files[file_idx].stem
            self.ax_files.text(
                0.06, (y_top + y_bot) / 2.0, clean_name,
                va="center", ha="left", fontsize=9.5,
                color=txt_color, fontweight=weight
            )
            self.row_hitboxes.append((y_bot, y_top, file_idx))

        self.fig.canvas.draw_idle()

    def select_file(self, new_idx):
        new_idx = max(0, min(len(self.json_files) - 1, new_idx))
        if new_idx == self.selected_idx:
            return
        self.selected_idx = new_idx

        # Auto-adjust page if selection moves out of visible window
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
    # Signal Plotting
    # --------------------------------------------------------------------------
    def on_checkbox_toggled(self, label):
        if "Syn_ECG" in label:
            self.show_ecg = not self.show_ecg
        elif "Syn_PPG" in label:
            self.show_ppg = not self.show_ppg
        elif "Syn_Label" in label:
            self.show_label = not self.show_label
        self.redraw_plot()

    def load_and_plot(self):
        filepath = self.json_files[self.selected_idx]
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.ppg_norm = normalize_0_to_1(data.get("Syn_PPG", []))
        self.ecg_norm = normalize_0_to_1(data.get("Syn_ECG", []))
        self.labels = np.asarray(data.get("Syn_Label", []), dtype=int)
        self.x = np.arange(len(self.ppg_norm))

        self.redraw_plot()

    def redraw_plot(self):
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
            tier = 0  # Alternates badge height when labels are close together

            for start, end, val in regions:
                if val == 0:
                    continue

                color = LABEL_COLORS.get(val, "#64748b")
                disease_name = LABEL_NAMES.get(val, f"Label {val}")

                self.ax_main.axvspan(start, end, color=color, alpha=0.22)

                mid_x = (start + end) / 2.0
                # If this badge is horizontally close to the previous one, stagger vertically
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

        # Axes & Grid Styling
        self.ax_main.set_ylim(-0.12, 2.75)
        self.ax_main.set_xlim(0, max(1, len(self.x) - 1))
        self.ax_main.set_yticks([0.5, 1.75])
        self.ax_main.set_yticklabels(["Syn_PPG\n(Normalized)", "Syn_ECG\n(Normalized)"], fontsize=10, fontweight="bold", color="#1e293b")
        self.ax_main.axhline(1.125, color="#94a3b8", linestyle="--", linewidth=0.9, alpha=0.7)
        self.ax_main.set_xlabel("Sample Index", fontsize=10, fontweight="bold", color="#334155")

        current_stem = self.json_files[self.selected_idx].stem
        self.ax_main.set_title(
            f"Record: {current_stem}   ({self.selected_idx + 1} / {len(self.json_files)})",
            fontsize=12, fontweight="bold", color="#0f172a", pad=10
        )
        self.ax_main.grid(True, axis="x", linestyle=":", color="#cbd5e1", alpha=0.8)
        self.ax_main.spines["top"].set_visible(False)
        self.ax_main.spines["right"].set_visible(False)

        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    SignalViewerGUI(DATA_FOLDER)