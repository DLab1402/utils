from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
import pywt
from scipy.ndimage import gaussian_filter
from scipy.signal import hilbert

try:
    from PyEMD import EEMD, EMD
except ImportError:
    EMD = None
    EEMD = None

try:
    from vmdpy import VMD
except ImportError:
    VMD = None


def decompose_signal(
    signal: np.ndarray,
    method: str = "emd",
    **kwargs: Any,
) -> np.ndarray:
    """Decomposes a 1D time-series signal into Intrinsic Mode Functions (IMFs).

    Args:
        signal: 1D numpy array of the input time-series signal.
        method: Decomposition algorithm ('emd', 'eemd', or 'vmd').
        **kwargs: Algorithm-specific parameters passed directly to the solver:
            - emd:
                * max_imf (int, default=-1): Maximum number of IMFs to extract (-1 = all).
                * spline_kind (str, default='cubic'): 'cubic', 'akima', 'pchip', 'linear', etc.
                * nbsym (int, default=2): Number of extrema used for mirror boundary extension.
                * FIXE (int, default=0): Fixed number of sifting iterations (if > 0).
                * FIXE_H (int, default=0): Fixed number of proto-IMF sifting iterations (if > 0).
                * std_thr (float, default=0.2), svar_thr (float, default=0.001),
                  total_power_thr (float, default=0.005), range_thr (float, default=0.001).
                * Any other keyword attribute supported by `PyEMD.EMD`.
            - eemd:
                * trials (int, default=100): Number of ensemble trials.
                * noise_width (float, default=0.05): Standard deviation of added Gaussian noise.
                * max_imf (int, default=-1): Maximum number of IMFs to extract (-1 = all).
                * ext_method (str, default='none'): 'none', 'rilling', 'mirror', 'wave'.
                * parallel (bool, default=False): Enable multiprocessing across trials.
                * processes (int, optional): Worker count when parallel=True.
                * Any `PyEMD.EMD` parameter (e.g., `spline_kind='akima'`, `FIXE_H=5`) to configure
                  the internal EMD solver inside EEMD.
            - vmd:
                * K (int, default=5): Number of modes to recover.
                * alpha (float, default=2000.0): Balancing parameter of data-fidelity constraint.
                * tau (float, default=0.0): Time-step of dual ascent (0 for noise-slack).
                * DC (int, default=0): True if first mode is put and kept at DC (0-freq).
                * init (int, default=1): 0 = all omegas start at 0, 1 = uniform, 2 = random.
                * tol (float, default=1e-7): Convergence tolerance criterion.

    Returns:
        2D numpy array of shape (num_imfs, signal_length).
    """
    sig = np.asarray(signal, dtype=float).flatten()
    if sig.size == 0:
        raise ValueError("Input signal cannot be empty.")

    method_clean = method.strip().lower()
    params = dict(kwargs)

    if method_clean == "emd":
        if EMD is None:
            raise ImportError("Install 'EMD-signal' via `pip install EMD-signal` to use EMD.")
        max_imf = params.pop("max_imf", -1)
        emd_solver = EMD(**params)
        imfs = emd_solver.emd(sig, max_imf=max_imf)
        return np.atleast_2d(imfs)

    if method_clean == "eemd":
        if EEMD is None:
            raise ImportError("Install 'EMD-signal' via `pip install EMD-signal` to use EEMD.")
        max_imf = params.pop("max_imf", -1)
        trials = params.pop("trials", 100)
        noise_width = params.pop("noise_width", 0.05)
        eemd_solver = EEMD(trials=trials, noise_width=noise_width, **params)
        imfs = eemd_solver.eemd(sig, max_imf=max_imf)
        return np.atleast_2d(imfs)

    if method_clean == "vmd":
        if VMD is None:
            raise ImportError("Install 'vmdpy' via `pip install vmdpy` to use VMD.")
        alpha = params.get("alpha", 2000.0)
        tau = params.get("tau", 0.0)
        k_modes = params.get("K", 5)
        dc = params.get("DC", 0)
        init = params.get("init", 1)
        tol = params.get("tol", 1e-7)
        imfs, _, _ = VMD(sig, alpha, tau, k_modes, dc, init, tol)
        return np.atleast_2d(imfs)

    raise ValueError(f"Unknown decomposition method '{method}'. Choose 'emd', 'eemd', or 'vmd'.")


def compute_hilbert_spectrum(
    imfs: np.ndarray,
    fs: float,
    freq_bins: int = 256,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
    hilbert_n: Optional[int] = None,
    smooth_sigma: Optional[Union[float, Tuple[float, float]]] = None,
    freq_clip: str = "drop",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the Hilbert-Huang time-frequency energy spectrum from IMFs.

    Args:
        imfs: 2D array of shape (num_imfs, N).
        fs: Sampling frequency in Hz.
        freq_bins: Number of frequency bins along the vertical axis.
        f_min: Minimum frequency in Hz.
        f_max: Maximum frequency in Hz (defaults to Nyquist fs / 2).
        hilbert_n: Number of Fourier components passed to `scipy.signal.hilbert(N=...)`.
            Defaults to N (no zero-padding).
        smooth_sigma: Optional Gaussian smoothing sigma (scalar or (sigma_freq, sigma_time))
            applied to the sparse time-frequency energy grid for clearer visualization.
        freq_clip: How to handle instantaneous frequencies outside [f_min, f_max]:
            - 'drop': Discard out-of-range frequency samples (default).
            - 'clamp': Clamp out-of-range frequencies to [f_min, f_max].

    Returns:
        Tuple of (time_vector, freq_vector, power_matrix[freq_bins, N]).
    """
    imfs = np.atleast_2d(imfs)
    num_imfs, n_samples = imfs.shape
    t = np.arange(n_samples) / fs
    f_max = f_max if f_max is not None else fs / 2.0

    freq_grid = np.linspace(f_min, f_max, freq_bins)
    hht_matrix = np.zeros((freq_bins, n_samples), dtype=float)

    for k in range(num_imfs):
        analytic = hilbert(imfs[k], N=hilbert_n)[:n_samples]
        inst_amp = np.abs(analytic) ** 2
        inst_phase = np.unwrap(np.angle(analytic))
        inst_freq = np.diff(inst_phase) / (2.0 * np.pi) * fs
        inst_freq = np.append(inst_freq, inst_freq[-1])

        if freq_clip == "clamp":
            inst_freq = np.clip(inst_freq, f_min, f_max)
            valid_mask = np.ones(n_samples, dtype=bool)
        elif freq_clip == "drop":
            valid_mask = (inst_freq >= f_min) & (inst_freq <= f_max)
        else:
            raise ValueError(f"Unsupported freq_clip '{freq_clip}'. Choose 'drop' or 'clamp'.")

        bin_indices = np.searchsorted(freq_grid, inst_freq[valid_mask]) - 1
        bin_indices = np.clip(bin_indices, 0, freq_bins - 1)
        time_indices = np.where(valid_mask)[0]

        np.add.at(hht_matrix, (bin_indices, time_indices), inst_amp[valid_mask])

    if smooth_sigma is not None:
        hht_matrix = gaussian_filter(hht_matrix, sigma=smooth_sigma)

    return t, freq_grid, hht_matrix


def compute_wavelet_spectrum(
    signal: np.ndarray,
    fs: float,
    wavelet: str = "cmor1.5-1.0",
    freq_bins: int = 128,
    f_min: float = 0.5,
    f_max: Optional[float] = None,
    scale_spacing: str = "linear",
    cwt_method: str = "conv",
    normalize_scales: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes the Continuous Wavelet Transform (CWT) time-frequency scalogram.

    Args:
        signal: 1D signal (or sum of selected IMFs).
        fs: Sampling frequency in Hz.
        wavelet: PyWavelets continuous wavelet name (e.g., 'cmor1.5-1.0', 'morl', 'mexh', 'cgau5').
        freq_bins: Number of frequency steps.
        f_min: Minimum frequency in Hz (must be > 0).
        f_max: Maximum frequency in Hz (defaults to fs / 2).
        scale_spacing: Frequency grid spacing ('linear' or 'log').
        cwt_method: Computation backend passed to `pywt.cwt` ('conv' or 'fft').
        normalize_scales: Divide power by scale to correct low-frequency energy bias.

    Returns:
        Tuple of (time_vector, freq_vector, power_matrix[freq_bins, N]).
    """
    sig = np.asarray(signal, dtype=float).flatten()
    n_samples = len(sig)
    t = np.arange(n_samples) / fs
    f_max = f_max if f_max is not None else fs / 2.0
    f_min = max(f_min, 1e-3)

    if scale_spacing == "linear":
        freqs = np.linspace(f_min, f_max, freq_bins)
    elif scale_spacing == "log":
        freqs = np.geomspace(f_min, f_max, freq_bins)
    else:
        raise ValueError(f"Unsupported scale_spacing '{scale_spacing}'. Choose 'linear' or 'log'.")

    central_freq = pywt.central_frequency(wavelet)
    scales = (central_freq * fs) / freqs

    coeffs, _ = pywt.cwt(sig, scales, wavelet, sampling_period=1.0 / fs, method=cwt_method)
    power = np.abs(coeffs) ** 2

    if normalize_scales:
        power = power / scales[:, np.newaxis]

    return t, freqs, power


def sketch_tf_spectrum(
    signal: np.ndarray,
    fs: float,
    decomp_method: str = "emd",
    spectrum_method: str = "hilbert",
    selected_imfs: Optional[List[int]] = None,
    decomp_kwargs: Optional[Dict[str, Any]] = None,
    spectrum_kwargs: Optional[Dict[str, Any]] = None,
    sketch_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Decomposes a time-series signal and sketches its time-frequency spectrum.

    Args:
        signal: 1D time-series input signal.
        fs: Sampling frequency in Hz.
        decomp_method: 'emd', 'eemd', or 'vmd'.
        spectrum_method: 'hilbert' or 'wavelet'.
        selected_imfs: Optional list of 0-based IMF indices to include (e.g., [0, 1, 2]). None uses all.
        decomp_kwargs: Parameter dictionary passed directly to `decompose_signal`.
        spectrum_kwargs: Parameter dictionary passed directly to `compute_hilbert_spectrum`
            or `compute_wavelet_spectrum`.
        sketch_options: Display & export customization dictionary:
            - figsize (tuple): Figure size (default (12, 8)).
            - cmap (str): Colormap name (default 'turbo').
            - log_scale (bool): Plot power in dB (10 * log10) (default False).
            - vmin (float, optional): Minimum color limit.
            - vmax (float, optional): Maximum color limit.
            - freq_yscale (str): Y-axis scale for frequency ('linear' or 'log', default 'linear').
            - show_imfs (bool): Plot decomposed IMF waveforms above spectrum (default True).
            - max_imfs_plot (int): Max number of IMFs to display in subplots (default 5).
            - title (str, optional): Custom figure title.
            - save_path (str, optional): File path to save figure (e.g., 'spectrum.png').
            - dpi (int): Resolution when saving figure (default 300).
            - show (bool): Whether to call `plt.show()` (default True).

    Returns:
        Dictionary containing 'imfs', 'active_imfs', 'time', 'freqs', 'power', and 'figure'.
    """
    decomp_kwargs = decomp_kwargs or {}
    spectrum_kwargs = spectrum_kwargs or {}
    opts = {
        "figsize": (12, 8),
        "cmap": "turbo",
        "log_scale": False,
        "vmin": None,
        "vmax": None,
        "freq_yscale": "linear",
        "show_imfs": True,
        "max_imfs_plot": 5,
        "title": None,
        "save_path": None,
        "dpi": 300,
        "show": True,
    }
    if sketch_options:
        opts.update(sketch_options)

    sig = np.asarray(signal, dtype=float).flatten()
    imfs = decompose_signal(sig, method=decomp_method, **decomp_kwargs)

    if selected_imfs is not None:
        active_imfs = imfs[selected_imfs]
    else:
        active_imfs = imfs

    spec_clean = spectrum_method.strip().lower()
    if spec_clean == "hilbert":
        t, freqs, power = compute_hilbert_spectrum(active_imfs, fs=fs, **spectrum_kwargs)
    elif spec_clean == "wavelet":
        reconstructed = np.sum(active_imfs, axis=0)
        t, freqs, power = compute_wavelet_spectrum(reconstructed, fs=fs, **spectrum_kwargs)
    else:
        raise ValueError(f"Unknown spectrum_method '{spectrum_method}'. Choose 'hilbert' or 'wavelet'.")

    plot_power = 10.0 * np.log10(power + 1e-12) if opts["log_scale"] else power
    cbar_label = "Power (dB)" if opts["log_scale"] else "Energy / Amplitude²"

    n_imf_plots = min(len(imfs), opts["max_imfs_plot"]) if opts["show_imfs"] else 0
    total_rows = 2 + n_imf_plots
    height_ratios = [1.2] + [0.8] * n_imf_plots + [2.2]

    fig, axes = plt.subplots(
        total_rows,
        1,
        figsize=opts["figsize"],
        sharex=True,
        gridspec_kw={"height_ratios": height_ratios},
    )

    # 1. Original Signal
    axes[0].plot(t, sig, color="black", linewidth=1.0)
    axes[0].set_ylabel("Original")
    axes[0].grid(True, alpha=0.3)
    default_title = f"{decomp_method.upper()} Decomposition + {spec_clean.capitalize()} Time-Frequency Spectrum"
    axes[0].set_title(opts["title"] or default_title, fontweight="bold")

    # 2. Decomposed IMF Subplots
    for i in range(n_imf_plots):
        ax_imf = axes[i + 1]
        is_selected = selected_imfs is None or (i in selected_imfs)
        line_color = "tab:blue" if is_selected else "tab:gray"
        line_alpha = 1.0 if is_selected else 0.45
        ax_imf.plot(t, imfs[i], color=line_color, alpha=line_alpha, linewidth=0.9)
        ax_imf.set_ylabel(f"IMF {i + 1}")
        ax_imf.grid(True, alpha=0.3)

    # 3. Time-Frequency Spectrum
    ax_spec = axes[-1]
    mesh = ax_spec.pcolormesh(
        t,
        freqs,
        plot_power,
        shading="auto",
        cmap=opts["cmap"],
        vmin=opts["vmin"],
        vmax=opts["vmax"],
    )
    ax_spec.set_yscale(opts["freq_yscale"])
    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_xlabel("Time (s)")
    cbar = fig.colorbar(mesh, ax=ax_spec, pad=0.015, aspect=25)
    cbar.set_label(cbar_label)

    plt.tight_layout()

    if opts["save_path"]:
        fig.savefig(opts["save_path"], dpi=opts["dpi"], bbox_inches="tight")

    if opts["show"]:
        plt.show()

    return {
        "imfs": imfs,
        "active_imfs": active_imfs,
        "time": t,
        "freqs": freqs,
        "power": power,
        "figure": fig,
    }


if __name__ == "__main__":
    # Synthetic PPG-like test signal (60 Hz, 10 seconds)
    fs_test = 60.0
    t_test = np.arange(0, 10, 1.0 / fs_test)
    test_signal = (
        1.0 * np.sin(2 * np.pi * 1.2 * t_test)
        + 0.4 * np.sin(2 * np.pi * 2.4 * t_test)
        + 0.3 * np.sin(2 * np.pi * 8.0 * t_test) * np.exp(-((t_test - 5.0) ** 2) / 0.5)
    )

    # Example 1: Custom EMD + Custom Hilbert Spectrum (Gaussian smoothed & zero-padded FFT)
    sketch_tf_spectrum(
        signal=test_signal,
        fs=fs_test,
        decomp_method="emd",
        spectrum_method="hilbert",
        decomp_kwargs={
            "max_imf": 5,
            "spline_kind": "akima",
            "nbsym": 3,
            "FIXE_H": 5,
        },
        spectrum_kwargs={
            "f_min": 0.0,
            "f_max": 12.0,
            "freq_bins": 256,
            "hilbert_n": 1024,
            "smooth_sigma": (1.5, 2.0),
            "freq_clip": "drop",
        },
        sketch_options={
            "cmap": "turbo",
            "log_scale": False,
            "show_imfs": True,
            "show": True,
        },
    )

    # Example 2: Custom EEMD + Custom Wavelet Spectrum (Complex Morlet, FFT CWT, scale normalized)
    sketch_tf_spectrum(
        signal=test_signal,
        fs=fs_test,
        decomp_method="eemd",
        spectrum_method="wavelet",
        selected_imfs=[0, 1],
        decomp_kwargs={
            "trials": 40,
            "noise_width": 0.05,
            "max_imf": 4,
            "spline_kind": "akima",
        },
        spectrum_kwargs={
            "wavelet": "cmor2.0-1.0",
            "f_min": 0.5,
            "f_max": 12.0,
            "freq_bins": 160,
            "scale_spacing": "linear",
            "cwt_method": "fft",
            "normalize_scales": True,
        },
        sketch_options={
            "cmap": "viridis",
            "log_scale": True,
            "show_imfs": True,
            "title": "EEMD + Wavelet Scalogram (Selected IMFs)",
            "show": True,
        },
    )

    # Example 3: Custom VMD + Hilbert Spectrum
    sketch_tf_spectrum(
        signal=test_signal,
        fs=fs_test,
        decomp_method="vmd",
        spectrum_method="hilbert",
        decomp_kwargs={"K": 3, "alpha": 1500.0, "tol": 1e-7},
        spectrum_kwargs={
            "f_min": 0.0,
            "f_max": 12.0,
            "smooth_sigma": 1.0,
        },
        sketch_options={
            "cmap": "inferno",
            "log_scale": True,
            "show_imfs": False,
            "show": True,
        },
    )