"""PlutoSDR / ANTSDR backend -- based on pyadi-iio.

Supports AD9361 + libiio-based SDR devices such as MicroPhase ANTSDR E310
and Analog Devices ADALM-Pluto.
"""

from __future__ import annotations

__all__ = [
    "PLUTO_FREQ_MAX_HZ",
    "PLUTO_FREQ_MIN_HZ",
    "PLUTO_RX_GAIN_MAX",
    "PLUTO_RX_GAIN_MIN",
    "PLUTO_SAMPLE_RATE_MAX",
    "PLUTO_TX_ATTN_MAX",
    "PLUTO_TX_ATTN_MIN",
    "PlutoDevice",
    "adi_available",
]

import logging

import numpy as np

from nearlink_sdr.phy.sdr_backend import SDRConfig, SDRDevice

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Conditional import of pyadi-iio
# ---------------------------------------------------------------------------

try:
    import adi

    _ADI_AVAILABLE = True
except ImportError:
    adi = None  # type: ignore[assignment]
    _ADI_AVAILABLE = False


def adi_available() -> bool:
    """Check whether pyadi-iio is installed in the current environment."""
    return _ADI_AVAILABLE


# ---------------------------------------------------------------------------
# PlutoSDR / ANTSDR hardware constants
# ---------------------------------------------------------------------------

# Default Pluto: 325 MHz - 3.8 GHz; extended ANTSDR E310: 70 MHz - 6 GHz
PLUTO_FREQ_MIN_HZ = 70e6
PLUTO_FREQ_MAX_HZ = 6e9
PLUTO_SAMPLE_RATE_MAX = 61.44e6  # AD9361 maximum sample rate
PLUTO_RX_GAIN_MIN = -3.0
PLUTO_RX_GAIN_MAX = 71.0
# Pluto TX uses attenuation values (negative dB), ranging from -89.75 to 0
PLUTO_TX_ATTN_MIN = -89.75
PLUTO_TX_ATTN_MAX = 0.0


class PlutoDevice(SDRDevice):
    """PlutoSDR / ANTSDR E310 device interface.

    Built on pyadi-iio's adi.Pluto class, providing a unified SDRDevice interface.
    """

    def __init__(self, config: SDRConfig):
        if not _ADI_AVAILABLE:
            raise RuntimeError(
                "pyadi-iio is not installed. Please run: pip install pyadi-iio pylibiio"
            )
        super().__init__(config)
        uri = config.device_args or "ip:192.168.2.1"
        logger.info("Connecting to PlutoSDR: %s", uri)
        self._sdr = adi.Pluto(uri=uri)
        self.configure()

    def configure(self) -> None:
        cfg = self._config
        sdr = self._sdr

        # Sample rate (shared by TX/RX)
        sdr.sample_rate = int(cfg.sample_rate_hz)

        # Center frequency
        freq_hz = int(cfg.center_freq_hz)
        sdr.rx_lo = freq_hz
        sdr.tx_lo = freq_hz

        # Gain
        sdr.gain_control_mode_chan0 = "manual"
        sdr.rx_hardwaregain_chan0 = cfg.rx_gain_db
        # Pluto TX uses attenuation: 0 dB = max power, -89.75 = min
        sdr.tx_hardwaregain_chan0 = self._gain_to_attn(cfg.tx_gain_db)

        # Bandwidth
        if cfg.bandwidth_hz > 0:
            sdr.rx_rf_bandwidth = int(cfg.bandwidth_hz)
            sdr.tx_rf_bandwidth = int(cfg.bandwidth_hz)
        else:
            sdr.rx_rf_bandwidth = int(cfg.sample_rate_hz)
            sdr.tx_rf_bandwidth = int(cfg.sample_rate_hz)

        # Buffer
        sdr.rx_buffer_size = cfg.rx_buffer_size
        sdr.tx_cyclic_buffer = False

        logger.info("PlutoSDR configuration complete: %s", self.status_string())

    @staticmethod
    def _gain_to_attn(gain_db: float) -> float:
        """Convert logical gain (0=min, 89.75=max) to Pluto TX attenuation."""
        attn = -max(0.0, min(89.75, gain_db))
        return max(PLUTO_TX_ATTN_MIN, min(PLUTO_TX_ATTN_MAX, attn))

    def set_frequency(self, freq_hz: float) -> None:
        freq_int = int(freq_hz)
        self._sdr.rx_lo = freq_int
        self._sdr.tx_lo = freq_int

    def set_sample_rate(self, rate_hz: float) -> None:
        self._sdr.sample_rate = int(rate_hz)
        self._config.sample_rate_hz = rate_hz

    def set_rx_gain(self, gain_db: float) -> None:
        self._sdr.rx_hardwaregain_chan0 = gain_db
        self._config.rx_gain_db = gain_db

    def set_tx_gain(self, gain_db: float) -> None:
        self._sdr.tx_hardwaregain_chan0 = self._gain_to_attn(gain_db)
        self._config.tx_gain_db = gain_db

    def set_bandwidth(self, bw_hz: float) -> None:
        bw_int = int(bw_hz) if bw_hz > 0 else int(self._config.sample_rate_hz)
        self._sdr.rx_rf_bandwidth = bw_int
        self._sdr.tx_rf_bandwidth = bw_int

    def transmit(self, samples: np.ndarray) -> int:
        # pyadi-iio accepts int16 (sc16) or complex directly;
        # adi.Pluto.tx() accepts complex64/128 arrays
        data = np.ascontiguousarray(samples.astype(np.complex64))
        self._sdr.tx(data)
        return len(data)

    def receive(self, num_samps: int) -> np.ndarray:
        # Resize RX buffer
        if self._sdr.rx_buffer_size != num_samps:
            self._sdr.rx_buffer_size = num_samps
        data = self._sdr.rx()
        return np.asarray(data, dtype=np.complex64)

    def close(self) -> None:
        # Stop TX (destroy buffer)
        self._sdr.tx_destroy_buffer()
        logger.info("PlutoSDR closed")

    def status_string(self) -> str:
        cfg = self._config
        return (
            f"[Pluto] CH{cfg.channel_num} ({cfg.band}) "
            f"Fc={cfg.center_freq_hz / 1e6:.1f}MHz "
            f"Rate={cfg.sample_rate_hz / 1e6:.1f}Msps "
            f"RXG={cfg.rx_gain_db:.1f}dB TXG={cfg.tx_gain_db:.1f}dB"
        )

    @property
    def sdr(self):
        """Return the underlying adi.Pluto object for advanced operations."""
        return self._sdr
