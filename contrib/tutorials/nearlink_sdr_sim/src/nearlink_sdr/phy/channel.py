"""TXS-10002-2025 Channel Models: AWGN / Rayleigh / Rician / Multipath Frequency-Selective Fading / Doppler Time-Varying / Multi-User Interference.

SparkLink SLE operates in the 2.4 GHz ISM band, typically for indoor short-range
communications. Referring to IEEE 802.15.4 / ITU-R P.1238 indoor channel parameters:
  - RMS delay spread: 10 to 50 ns
  - Rician K-factor: 3 to 10 dB (LOS)
  - Maximum Doppler shift: < 50 Hz (pedestrian speed)

The Doppler time-varying channel uses Jakes' sum-of-sinusoids model to generate
temporally correlated fading sequences with the classic U-shaped power spectral
density and autocorrelation function J₀(2π·f_d·Δt).

The multi-user interference model supports co-channel and adjacent-channel
interference based on receiver selectivity requirements in Clause 8.3.2 of the
TXS-10002-2025 standard.
"""


__all__ = [
    "PDP_2TAP",
    "PDP_INDOOR_OFFICE",
    "ChannelConfig",
    "ChannelModel",
    "InterferenceConfig",
    "add_interference",
    "compute_sinr",
]


from dataclasses import dataclass, field

import numpy as np
from scipy.special import j0 as bessel_j0

# ── Typical Indoor Power Delay Profiles (PDPs) ──

# Simplified 2-tap model: direct path + one reflected path
PDP_2TAP = [
    (0, 0.0),       # Direct path, 0 dB
    (1, -10.0),      # Reflected path, -10 dB, 1-symbol delay
]

# ITU Indoor Office B (simplified 6-tap model, relative delay in symbol periods)
PDP_INDOOR_OFFICE = [
    (0, 0.0),
    (1, -3.6),
    (2, -6.5),
    (3, -9.4),
    (4, -12.4),
    (5, -15.4),
]


@dataclass
class ChannelConfig:
    """Channel configuration parameters.

    :ivar snr_db: Signal-to-noise ratio (dB).
    :ivar channel_type: "awgn" | "rayleigh" | "rician" | "multipath".
    :ivar rician_k_db: Rician K-factor (dB), used only in "rician" mode.
    :ivar pdp: Power delay profile [(delay_samples, power_dB), ...], used only in "multipath" mode.
    :ivar max_doppler_hz: Maximum Doppler shift (Hz). 0 indicates quasi-static.
    :ivar symbol_rate_hz: Symbol rate (Hz), used to compute normalized Doppler shift.
    :ivar n_sinusoids: Number of Jakes model sinusoids; larger values yield a more accurate spectrum.
    :ivar seed: Random seed.
    """
    snr_db: float = 10.0
    channel_type: str = "awgn"
    rician_k_db: float = 6.0
    pdp: list[tuple[int, float]] = field(default_factory=lambda: list(PDP_2TAP))
    max_doppler_hz: float = 0.0
    symbol_rate_hz: float = 1e6
    n_sinusoids: int = 16
    seed: int | None = None


class ChannelModel:
    """Multi-mode channel model supporting AWGN / flat fading / frequency-selective fading."""

    def __init__(self, snr_db: float = 10.0, config: ChannelConfig | None = None):
        if config is not None:
            self.cfg = config
        else:
            self.cfg = ChannelConfig(snr_db=snr_db)
        self._rng = np.random.default_rng(self.cfg.seed)
        self._last_taps: np.ndarray | None = None

    # ── Public Interface ──

    def apply_awgn(self, signal: np.ndarray, sps: int = 1) -> np.ndarray:
        """Add AWGN noise only.

        :param sps: Samples per symbol, used to compensate for power dilution from upsampling/RRC. Default 1.
        """
        return self._add_noise(signal, self.cfg.snr_db, sps)

    def apply_fading(self, signal: np.ndarray, sps: int = 1) -> np.ndarray:
        """Apply fading + AWGN according to config type and cache channel coefficients in last_taps.

        :param sps: Samples per symbol, used to compensate for power dilution from upsampling/RRC. Default 1.
        """
        ct = self.cfg.channel_type
        n = len(signal)
        if ct == "awgn":
            self._last_taps = np.ones((1, n), dtype=complex)
            return self._add_noise(signal, self.cfg.snr_db, sps)
        elif ct == "rayleigh":
            h = self._gen_rayleigh_coeffs(n)
            self._last_taps = h.reshape(1, -1)
            return self._add_noise(signal * h, self.cfg.snr_db, sps)
        elif ct == "rician":
            h = self._gen_rician_coeffs(n)
            self._last_taps = h.reshape(1, -1)
            return self._add_noise(signal * h, self.cfg.snr_db, sps)
        elif ct == "multipath":
            taps = self._gen_multipath_taps(n)
            self._last_taps = taps
            faded = self._apply_multipath_taps(signal, taps)
            return self._add_noise(faded, self.cfg.snr_db, sps)
        else:
            raise ValueError(f"Unknown channel type: {ct}")

    @property
    def last_taps(self) -> np.ndarray | None:
        """Channel coefficients used in the previous apply_fading call, for equalizer use."""
        return self._last_taps

    def get_channel_taps(self, n_symbols: int) -> np.ndarray:
        """Return channel tap coefficient matrix (n_taps × n_symbols) for equalizer use.

        For flat fading: returns (1, n_symbols).
        For multipath: returns (max_delay+1, n_symbols).
        """
        ct = self.cfg.channel_type
        if ct == "awgn":
            return np.ones((1, n_symbols), dtype=complex)
        elif ct == "rayleigh":
            return self._gen_rayleigh_coeffs(n_symbols).reshape(1, -1)
        elif ct == "rician":
            return self._gen_rician_coeffs(n_symbols).reshape(1, -1)
        elif ct == "multipath":
            return self._gen_multipath_taps(n_symbols)
        else:
            raise ValueError(f"Unknown channel type: {ct}")

    @property
    def noise_variance(self) -> float:
        """AWGN noise variance (per real/imag dimension, assuming unit signal power)."""
        snr_lin = 10.0 ** (self.cfg.snr_db / 10.0)
        return 1.0 / (2.0 * snr_lin) if snr_lin > 0 else 1e10

    # ── Flat Fading ──

    def _rayleigh_flat(self, signal: np.ndarray) -> np.ndarray:
        h = self._gen_rayleigh_coeffs(len(signal))
        self._last_taps = h.reshape(1, -1)
        return signal * h

    def _rician_flat(self, signal: np.ndarray) -> np.ndarray:
        h = self._gen_rician_coeffs(len(signal))
        self._last_taps = h.reshape(1, -1)
        return signal * h

    def _gen_rayleigh_coeffs(self, n: int) -> np.ndarray:
        """Generate Rayleigh fading coefficients.

        When max_doppler_hz > 0, uses Jakes' sum-of-sinusoids model to produce
        temporally correlated fading with the classic U-shaped power spectral
        density; otherwise quasi-static (constant coefficient across the segment).
        """
        if self.cfg.max_doppler_hz <= 0:
            h = (self._rng.standard_normal() + 1j * self._rng.standard_normal()) / np.sqrt(2)
            return np.full(n, h)
        return self._jakes_fading(n)

    def _gen_rician_coeffs(self, n: int) -> np.ndarray:
        """Generate Rician fading coefficients. K = LOS power / scattered power."""
        k_lin = 10.0 ** (self.cfg.rician_k_db / 10.0)
        los_amp = np.sqrt(k_lin / (k_lin + 1.0))
        scatter_amp = np.sqrt(1.0 / (k_lin + 1.0))

        if self.cfg.max_doppler_hz <= 0:
            scatter = (self._rng.standard_normal() + 1j * self._rng.standard_normal()) / np.sqrt(2)
            h = los_amp + scatter_amp * scatter
            return np.full(n, h)
        scatter = self._jakes_fading(n)
        return los_amp + scatter_amp * scatter

    # ── Jakes Sum-of-Sinusoids Model ──

    def _jakes_fading(self, n: int) -> np.ndarray:
        """Generate a temporally correlated fading sequence using Jakes' sum-of-sinusoids method.

        Superimposes N_osc sinusoidal components with uniformly distributed angles
        of arrival and random initial phases. The output autocorrelation approximates
        J₀(2π·f_d·Δt).

        Reference: W.C. Jakes, "Microwave Mobile Communications", 1974
        """
        fd = self.cfg.max_doppler_hz
        fs = self.cfg.symbol_rate_hz
        n_osc = self.cfg.n_sinusoids

        t = np.arange(n, dtype=np.float64) / fs

        # Random initial phases
        phi = self._rng.uniform(0, 2 * np.pi, n_osc)
        theta = self._rng.uniform(0, 2 * np.pi, n_osc)

        # Uniformly distributed angles of arrival
        alpha = (2 * np.pi * np.arange(1, n_osc + 1) + phi) / (4 * n_osc)

        # I/Q sinusoidal superposition
        h_i = np.zeros(n, dtype=np.float64)
        h_q = np.zeros(n, dtype=np.float64)
        for k in range(n_osc):
            cos_alpha = np.cos(alpha[k])
            w_d_cos = 2 * np.pi * fd * cos_alpha
            h_i += np.cos(w_d_cos * t + theta[k])
            h_q += np.sin(w_d_cos * t + theta[k])

        scale = 1.0 / np.sqrt(n_osc)
        return (h_i + 1j * h_q) * scale

    # ── Multipath Frequency-Selective Fading ──

    def _multipath(self, signal: np.ndarray) -> np.ndarray:
        """Apply multipath channel (FIR convolution model)."""
        taps = self._gen_multipath_taps(len(signal))
        self._last_taps = taps
        return self._apply_multipath_taps(signal, taps)

    @staticmethod
    def _apply_multipath_taps(signal: np.ndarray, taps: np.ndarray) -> np.ndarray:
        """Perform FIR multipath convolution on the signal using given tap coefficients."""
        n_taps = taps.shape[0]
        n = len(signal)
        out = np.zeros(n, dtype=complex)
        for k in range(n_taps):
            delay = k
            if delay < n:
                shifted = np.zeros(n, dtype=complex)
                shifted[delay:] = signal[:n - delay]
                out += taps[k, :n] * shifted
        return out

    def _gen_multipath_taps(self, n: int) -> np.ndarray:
        """Generate multipath channel tap coefficients.

        Returns a complex matrix of shape (n_taps, n), where each row corresponds
        to a multipath component. When max_doppler_hz > 0, each path independently
        uses the Jakes model to produce time-varying coefficients.
        """
        pdp = self.cfg.pdp
        n_taps = len(pdp)
        taps = np.zeros((n_taps, n), dtype=complex)

        for i, (_, power_db) in enumerate(pdp):
            amp = 10.0 ** (power_db / 20.0)
            if self.cfg.max_doppler_hz <= 0:
                h = (self._rng.standard_normal() + 1j * self._rng.standard_normal()) / np.sqrt(2)
                taps[i, :] = amp * h
            else:
                taps[i, :] = amp * self._jakes_fading(n)

        # Normalize so that total average power equals 1
        total_power = np.sum([10.0 ** (p / 10.0) for _, p in pdp])
        taps /= np.sqrt(total_power)

        return taps

    # ── AWGN ──

    def _add_noise(self, signal: np.ndarray, snr_db: float, sps: int = 1) -> np.ndarray:
        snr_linear = 10.0 ** (snr_db / 10.0)
        signal_power = np.mean(np.abs(signal) ** 2) * sps
        if signal_power < 1e-20:
            return signal.copy()
        noise_power = signal_power / snr_linear
        noise = np.sqrt(noise_power / 2) * (
            self._rng.standard_normal(signal.shape)
            + 1j * self._rng.standard_normal(signal.shape)
        )
        return signal + noise

    # ── Doppler Statistical Verification ──

    def doppler_autocorrelation(self, n: int, max_lag: int = 64) -> np.ndarray:
        """Compute the normalized autocorrelation function of the Jakes fading sequence to verify J₀ behavior.

        Returns a real array of length max_lag, r[k] = Re{E[h(n)·h*(n+k)]} / E[|h|²].
        """
        h = self._jakes_fading(n + max_lag)
        r = np.zeros(max_lag)
        power = np.mean(np.abs(h) ** 2)
        if power < 1e-20:
            return r
        for k in range(max_lag):
            r[k] = np.real(np.mean(h[:n] * np.conj(h[k:k + n]))) / power
        return r

    def theoretical_autocorrelation(self, max_lag: int = 64) -> np.ndarray:
        """Theoretical autocorrelation function J₀(2π·f_d·k/f_s) for reference comparison."""
        fd = self.cfg.max_doppler_hz
        fs = self.cfg.symbol_rate_hz
        k = np.arange(max_lag)
        return bessel_j0(2 * np.pi * fd * k / fs)


# ── Multi-User Interference Model (TXS-10002-2025 §8.3.2) ──


@dataclass
class InterferenceConfig:
    """Interference source configuration.

    :ivar sir_db: Signal-to-interference ratio (dB), i.e., S/I.
    :ivar freq_offset_hz: Center frequency offset of the interfering signal relative to the desired signal (Hz).
        0 indicates co-channel interference.
    :ivar interferer_bw_hz: Bandwidth of the interfering signal (Hz), for spectral shaping.
        0 indicates the same bandwidth as the desired signal (no filtering).
    :ivar seed: Random seed.
    """
    sir_db: float = 10.0
    freq_offset_hz: float = 0.0
    interferer_bw_hz: float = 0.0
    seed: int | None = None


def add_interference(
    signal: np.ndarray,
    interferers: list[InterferenceConfig],
    sample_rate_hz: float = 1e6,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Superimpose multiple interference sources onto the signal.

    Each interference source independently generates a random IQ sequence of the
    same length as the desired signal, scaled by SIR and added to the signal.
    Supports both co-channel and adjacent-channel interference (via frequency offset).

    :param signal: Desired signal (complex IQ).
    :param interferers: List of interference source configurations.
    :param sample_rate_hz: Sample rate (Hz).
    :param rng: Optional random number generator.

    :returns: Signal with superimposed interference.
    """
    n = len(signal)
    result = signal.copy()
    sig_power = np.mean(np.abs(signal) ** 2)
    if sig_power < 1e-20:
        return result

    for intf in interferers:
        local_rng = np.random.default_rng(intf.seed) if intf.seed is not None else (
            rng if rng is not None else np.random.default_rng()
        )

        # Generate interfering baseband signal (random QPSK-like)
        intf_signal = (
            local_rng.standard_normal(n) + 1j * local_rng.standard_normal(n)
        ) / np.sqrt(2)

        # Scale by SIR: P_intf = P_sig / SIR_linear
        sir_lin = 10.0 ** (intf.sir_db / 10.0)
        intf_power = sig_power / sir_lin
        intf_signal *= np.sqrt(intf_power / np.mean(np.abs(intf_signal) ** 2))

        # Frequency offset (adjacent-channel interference)
        if intf.freq_offset_hz != 0.0:
            t = np.arange(n) / sample_rate_hz
            intf_signal *= np.exp(1j * 2 * np.pi * intf.freq_offset_hz * t)

        result += intf_signal

    return result


def compute_sinr(
    signal: np.ndarray,
    noise_signal: np.ndarray,
    interference_signal: np.ndarray,
) -> float:
    """Compute SINR (dB).

    :param signal: Clean desired signal.
    :param noise_signal: Received signal with noise (signal + noise, without interference).
    :param interference_signal: Received signal with interference (signal + noise + interference).

    :returns: SINR (dB).
    """
    s_power = np.mean(np.abs(signal) ** 2)
    n_power = np.mean(np.abs(noise_signal - signal) ** 2)
    i_power = np.mean(np.abs(interference_signal - noise_signal) ** 2)
    denominator = n_power + i_power
    if denominator < 1e-20:
        return 100.0
    return float(10.0 * np.log10(s_power / denominator))
