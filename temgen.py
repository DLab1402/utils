import json
import os
import random
from typing import Tuple

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt, savgol_filter
from sklearn.ensemble import IsolationForest


class PPGTemplateExtractor:
    """Extracts, normalizes, and filters individual pulse templates from a PPG signal."""

    def __init__(self, sampling_rate: float = 60.0, target_samples: int = 128):
        self.fs = sampling_rate
        self.target_samples = target_samples

    def bandpass_filter(
        self, raw_signal: np.ndarray, lowcut: float = 0.5, highcut: float = 8.0, order: int = 4
    ) -> np.ndarray:
        """Applies a zero-phase Butterworth bandpass filter to remove DC drift and high-frequency noise."""
        nyquist = 0.5 * self.fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = butter(order, [low, high], btype="band")
        return filtfilt(b, a, raw_signal)

    def detect_peaks_and_feet(self, filtered_signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Finds systolic peaks and diastolic feet (valleys) on the filtered PPG signal."""
        _, results = nk.ppg_peaks(filtered_signal, sampling_rate=self.fs)
        peak_idx = np.asarray(results["PPG_Peaks"], dtype=int)

        if len(peak_idx) < 2:
            return peak_idx, np.array([], dtype=int)

        valley_idx = []
        for i in range(len(peak_idx) - 1):
            start, end = peak_idx[i], peak_idx[i + 1]
            # Search on the filtered signal (inclusive of end) to avoid baseline drift bias
            segment = filtered_signal[start : end + 1]
            local_min = int(np.argmin(segment))
            valley_idx.append(start + local_min)

        return peak_idx, np.asarray(valley_idx, dtype=int)

    def compute_baseline_spline(self, valley_idx: np.ndarray, signal: np.ndarray) -> np.ndarray:
        """Interpolates a cubic spline across diastolic feet to estimate residual baseline wander."""
        valley_vals = signal[valley_idx]
        cs = CubicSpline(valley_idx, valley_vals, extrapolate=True)
        return cs(np.arange(len(signal)))

    def normalize_beat(self, beat_segment: np.ndarray) -> np.ndarray:
        """Detrends, smooths, resamples, and min-max normalizes a single foot-to-foot pulse."""
        n = len(beat_segment)
        if n < 4:
            return np.zeros(self.target_samples)

        # Linearly detrend so start and end points anchor at 0
        x = np.arange(n)
        slope = (beat_segment[-1] - beat_segment[0]) / (n - 1)
        baseline = slope * x + beat_segment[0]
        detrended = beat_segment - baseline

        # Adaptive odd window length for Savitzky-Golay smoothing
        win_len = min(7, n if n % 2 == 1 else n - 1)
        if win_len >= 5:
            smoothed = savgol_filter(detrended, window_length=win_len, polyorder=2)
        else:
            smoothed = detrended

        # Resample to fixed length using linear interpolation (avoids FFT boundary ringing)
        x_old = np.linspace(0.0, 1.0, n)
        x_new = np.linspace(0.0, 1.0, self.target_samples)
        resampled = np.interp(x_new, x_old, smoothed)

        # Normalize amplitude to [0, 1]
        amp_range = np.max(resampled) - np.min(resampled)
        if amp_range > 1e-8:
            resampled = (resampled - np.min(resampled)) / amp_range

        return resampled

    def extract_templates(
        self, raw_ppg: np.ndarray, contamination: float = 0.1
    ) -> dict:
        """
        Full pipeline: filters signal, detects fiducial points, extracts foot-to-foot beats,
        rejects motion artifacts via IsolationForest, and computes a mean pulse template.
        """
        raw_signal = np.asarray(raw_ppg, dtype=float)
        filtered = self.bandpass_filter(raw_signal)
        peaks, valleys = self.detect_peaks_and_feet(filtered)

        if len(valleys) < 2:
            raise ValueError("Insufficient pulse cycles detected to extract templates.")

        baseline = self.compute_baseline_spline(valleys, filtered)
        detrended_signal = filtered - baseline

        beats = []
        for i in range(len(valleys) - 1):
            segment = detrended_signal[valleys[i] : valleys[i + 1] + 1]
            beats.append(self.normalize_beat(segment))

        beats = np.asarray(beats)

        # Filter out corrupted/anomalous beats using IsolationForest
        if len(beats) >= 5:
            clf = IsolationForest(contamination=contamination, random_state=42)
            inlier_mask = clf.fit_predict(beats) == 1
            clean_beats = beats[inlier_mask] if np.any(inlier_mask) else beats
        else:
            inlier_mask = np.ones(len(beats), dtype=bool)
            clean_beats = beats

        mean_template = np.mean(clean_beats, axis=0)

        return {
            "filtered": filtered,
            "baseline": baseline,
            "detrended": detrended_signal,
            "peaks": peaks,
            "valleys": valleys,
            "all_beats": beats,
            "inlier_mask": inlier_mask,
            "clean_beats": clean_beats,
            "mean_template": mean_template,
        }


if __name__ == "__main__":
    data_dir = "H:/My Drive/valid_data_8_2_26_resample2"
    files = sorted([f for f in os.listdir(data_dir) if f.endswith(".json")])

    file_idx = 90
    file_path = os.path.join(data_dir, files[file_idx])

    with open(file_path, "r") as f:
        data = json.load(f)

    raw_ppg = np.asarray(data["PPG"], dtype=float)
    extractor = PPGTemplateExtractor(sampling_rate=60.0, target_samples=128)
    output = extractor.extract_templates(raw_ppg)

    peaks = output["peaks"]
    valleys = output["valleys"]
    filtered = output["filtered"]
    baseline = output["baseline"]
    detrended = output["detrended"]

    # Highlight a specific beat safely
    beat_idx = min(60, len(valleys) - 2)
    f1, f2 = valleys[beat_idx], valleys[beat_idx + 1]
    print(f"File index: {file_idx} | Highlighted beat: {beat_idx} (samples {f1}–{f2})")

    fig, ax = plt.subplots(4, 1, figsize=(11, 8))

    # (a) Raw PPG
    ax[0].plot(raw_ppg, color="tab:blue")
    ax[0].set_xlim(500, 8000)
    ax[0].set_title("(a) Raw PPG Signal", fontweight="bold")
    ax[0].set_ylabel("Amplitude")
    ax[0].grid(True, alpha=0.4)

    # (b) Bandpass Filtered + Peaks/Valleys + Baseline Spline
    ax[1].plot(filtered, label="Filtered PPG")
    ax[1].plot(peaks, filtered[peaks], "ro", markersize=4, label="Systolic Peaks")
    ax[1].plot(valleys, filtered[valleys], "ko", markersize=4, label="Diastolic Feet")
    ax[1].plot(baseline, "--", color="tab:orange", label="Baseline Spline")
    ax[1].set_xlim(500, 8000)
    ax[1].set_ylim(-100, 100)
    ax[1].set_title("(b) Filtered Signal & Fiducial Points", fontweight="bold")
    ax[1].set_ylabel("Amplitude")
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].grid(True, alpha=0.4)

    # (c) Baseline-Corrected Signal
    ax[2].plot(detrended, color="tab:green")
    ax[2].axvspan(f1, f2, color="red", alpha=0.25, label="Selected Beat")
    ax[2].set_xlim(500, 8000)
    ax[2].set_ylim(-25, 110)
    ax[2].set_title("(c) Baseline-Corrected PPG", fontweight="bold")
    ax[2].set_ylabel("Amplitude")
    ax[2].set_xlabel("Samples")
    ax[2].grid(True, alpha=0.4)

    # (d) Extracted Clean Beats & Ensemble Mean Template
    for beat in output["clean_beats"]:
        ax[3].plot(beat, color="gray", alpha=0.25)
    ax[3].plot(output["mean_template"], color="tab:red", linewidth=2, label="Mean Pulse Template")
    ax[3].set_title(
        f"(d) Normalized Pulse Templates ({len(output['clean_beats'])}/{len(output['all_beats'])} valid beats)",
        fontweight="bold",
    )
    ax[3].set_ylabel("Normalized Amp")
    ax[3].set_xlabel("Resampled Points (0–127)")
    ax[3].legend(loc="upper right", fontsize=8)
    ax[3].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.show()