"""TXS-10002-2025 Equalizer: ZF / MMSE frequency-domain and time-domain equalization.

For SparkLink SLE PSK modulation (frame types 2-4), the receiver requires
channel equalization to mitigate inter-symbol interference (ISI) caused by
multipath fading.
"""


__all__ = [
    "equalize_1tap",
    "equalize_mmse_freq",
    "equalize_mmse_time",
    "equalize_zf",
    "estimate_channel_freq",
]


import numpy as np


def equalize_zf(rx_signal: np.ndarray, channel_freq: np.ndarray) -> np.ndarray:
    """Zero-Forcing (ZF) frequency-domain equalization.

    :param rx_signal: Received signal (time domain).
    :param channel_freq: Channel frequency response H[k], length equal to FFT length of rx_signal.

    :returns: Equalized time-domain signal.
    """
    n = len(rx_signal)
    rx_freq = np.fft.fft(rx_signal, n)
    # Avoid division by zero
    h_safe = np.where(np.abs(channel_freq[:n]) > 1e-10, channel_freq[:n], 1e-10)
    eq_freq = rx_freq / h_safe
    return np.fft.ifft(eq_freq, n)


def equalize_mmse_freq(
    rx_signal: np.ndarray,
    channel_freq: np.ndarray,
    noise_var: float,
) -> np.ndarray:
    """MMSE frequency-domain equalization.

    H_mmse[k] = conj(H[k]) / (|H[k]|^2 + sigma^2)

    :param rx_signal: Received signal (time domain).
    :param channel_freq: Channel frequency response H[k].
    :param noise_var: Noise variance sigma^2.

    :returns: Equalized time-domain signal.
    """
    n = len(rx_signal)
    rx_freq = np.fft.fft(rx_signal, n)
    h = channel_freq[:n]
    w = np.conj(h) / (np.abs(h) ** 2 + noise_var)
    eq_freq = rx_freq * w
    return np.fft.ifft(eq_freq, n)


def estimate_channel_freq(
    rx_signal: np.ndarray,
    tx_known: np.ndarray,
    n_fft: int | None = None,
) -> np.ndarray:
    """Frequency-domain channel estimation (LS) based on a known training sequence.

    H_est[k] = Y[k] / X[k]

    :param rx_signal: Received training sequence.
    :param tx_known: Known transmitted training sequence.
    :param n_fft: FFT length, defaults to the signal length.

    :returns: Estimated channel frequency response.
    """
    if n_fft is None:
        n_fft = max(len(rx_signal), len(tx_known))

    rx_freq = np.fft.fft(rx_signal, n_fft)
    tx_freq = np.fft.fft(tx_known, n_fft)

    # LS estimation, avoiding division by zero
    tx_safe = np.where(np.abs(tx_freq) > 1e-10, tx_freq, 1e-10)
    h_est = rx_freq / tx_safe

    return h_est


def equalize_mmse_time(
    rx_signal: np.ndarray,
    channel_taps: np.ndarray,
    noise_var: float,
    n_taps_eq: int = 11,
) -> np.ndarray:
    """MMSE time-domain equalizer (FIR Wiener filter).

    Computes the MMSE-optimal FIR filter coefficients:
        w = R^{-1} p
    where R = autocorrelation of h + noise, and p = cross-correlation between h and desired delay.

    :param rx_signal: Received signal.
    :param channel_taps: Channel impulse response h[0], h[1], ..., h[L-1].
    :param noise_var: Noise variance.
    :param n_taps_eq: Equalizer FIR tap length.

    :returns: Equalized signal.
    """
    h = np.asarray(channel_taps, dtype=complex).flatten()
    l_h = len(h)
    l_eq = n_taps_eq

    # Autocorrelation: r_hh[k] = sum_l h[l] * conj(h[l-k])
    r_hh = np.correlate(h, h, mode='full')
    center_rh = l_h - 1

    # Construct Toeplitz matrix R
    R = np.zeros((l_eq, l_eq), dtype=complex)
    for i in range(l_eq):
        for j in range(l_eq):
            lag = i - j
            idx = center_rh + lag
            if 0 <= idx < len(r_hh):
                R[i, j] = r_hh[idx]
    R += noise_var * np.eye(l_eq)

    # Optimal delay (group delay compensation introduced by mode='same')
    delay = (l_eq - 1) // 2

    # Cross-correlation vector p[i] = conj(h[delay - i])
    p = np.zeros(l_eq, dtype=complex)
    for i in range(l_eq):
        k = delay - i
        if 0 <= k < l_h:
            p[i] = np.conj(h[k])

    # Solve Wiener-Hopf equation
    w = np.linalg.solve(R, p)

    # Apply FIR filtering
    return np.convolve(rx_signal, w, mode='same')


def equalize_1tap(
    rx_symbols: np.ndarray,
    h_coeffs: np.ndarray,
    noise_var: float = 0.0,
    method: str = "mmse",
) -> np.ndarray:
    """Per-symbol 1-tap equalization (flat-fading channel).

    :param rx_symbols: Received symbols.
    :param h_coeffs: Per-symbol channel coefficients (same length as rx_symbols).
    :param noise_var: Noise variance, used only for MMSE.
    :param method: "zf" or "mmse".

    :returns: Equalized symbols.
    """
    h = np.asarray(h_coeffs, dtype=complex)
    if method == "zf":
        h_safe = np.where(np.abs(h) > 1e-10, h, 1e-10 + 0j)
        return rx_symbols / h_safe
    elif method == "mmse":
        w = np.conj(h) / (np.abs(h) ** 2 + noise_var)
        return rx_symbols * w
    else:
        raise ValueError(f"Unknown method: {method}")
