import numpy as np
import pywt
from typing import Dict, Tuple


def verify_idwt_roundtrip(
    signal: np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
    mode: str = "periodization",
    atol: float = 1e-10,
) -> Dict[str, float]:
    """
    Verifies perfect reconstruction (DWT -> IDWT) and documents numerical error tolerances.
    """
    sig = np.array(signal, dtype=np.float64, copy=True)
    coeffs = pywt.wavedec(sig, wavelet=wavelet, level=level, mode=mode)
    reconstructed = pywt.waverec(coeffs, wavelet=wavelet, mode=mode)[: len(sig)]

    diff = np.abs(sig - reconstructed)
    max_abs_err = float(np.max(diff))
    rmse = float(np.sqrt(np.mean(diff**2)))
    rel_l2_err = float(np.linalg.norm(diff) / (np.linalg.norm(sig) + 1e-12))

    return {
        "wavelet": wavelet,
        "level": level,
        "max_abs_error": max_abs_err,
        "rmse": rmse,
        "relative_l2_error": rel_l2_err,
        "passed": max_abs_err <= atol,
    }


def denoise_window(
    window: np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
    mode: str = "symmetric",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Applies DWT soft-thresholding (VisuShrink) on a single historical window
    and extracts multi-resolution energy features at the right-hand (current) boundary.
    """
    win = np.array(window, dtype=np.float64, copy=True)
    coeffs = pywt.wavedec(win, wavelet=wavelet, level=level, mode=mode)
    cA = coeffs[0]
    details = coeffs[1:]

    # Robust noise estimate from finest detail level (MAD estimator)
    sigma = np.median(np.abs(details[-1])) / 0.6745
    threshold = sigma * np.sqrt(2.0 * np.log(len(win)))

    denoised_details = [
        pywt.threshold(d, value=threshold, mode="soft") for d in details
    ]
    denoised = pywt.waverec([cA] + denoised_details, wavelet=wavelet, mode=mode)[
        : len(win)
    ]

    # Multi-resolution energy distribution (computed on mean-centered window to remove DC price offset)
    centered_coeffs = pywt.wavedec(win - np.mean(win), wavelet=wavelet, level=level, mode=mode)
    cA_c, details_c = centered_coeffs[0], centered_coeffs[1:]
    total_energy = float(np.sum(cA_c**2) + sum(np.sum(d**2) for d in details_c) + 1e-12)

    features = {
        "wt_denoised_val": float(denoised[-1]),
        "wt_denoised_slope": float(denoised[-1] - denoised[-2]),
        "wt_residual": float(win[-1] - denoised[-1]),
        "wt_approx_energy_ratio": float(np.sum(cA_c**2) / total_energy),
    }
    for idx, d in enumerate(details_c, start=1):
        features[f"wt_d{level - idx + 1}_energy_ratio"] = float(
            np.sum(d**2) / total_energy
        )

    return denoised, features


def causal_wavelet_transform(
    series: np.ndarray,
    window_size: int = 64,
    wavelet: str = "db4",
    level: int = 3,
) -> Tuple[np.ndarray, list]:
    """
    Computes rolling causal wavelet features using ONLY data up to index t.
    Guarantees zero look-ahead bias and parity with bar-by-bar live execution.
    """
    sig = np.array(series, dtype=np.float64, copy=True)
    n = len(sig)
    denoised_out = np.full(n, np.nan)
    feature_rows = [None] * n

    for t in range(window_size - 1, n):
        win = sig[t - window_size + 1 : t + 1]
        denoised_win, feats = denoise_window(win, wavelet=wavelet, level=level)
        denoised_out[t] = denoised_win[-1]
        feature_rows[t] = feats

    return denoised_out, feature_rows