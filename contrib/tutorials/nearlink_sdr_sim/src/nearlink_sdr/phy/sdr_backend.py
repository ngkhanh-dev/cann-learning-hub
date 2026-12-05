"""SDR hardware backend abstraction layer.

Defines a unified interface independent of specific SDR hardware, supporting UHD (USRP),
pyadi-iio (PlutoSDR/ANTSDR), and Mock (hardware-free simulation) backends. Any backend
implementing the SDRDevice interface can be plugged into SLETransceiver.
"""

from __future__ import annotations

__all__ = [
    "SDRConfig",
    "SDRDevice",
    "create_device",
]

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from nearlink_sdr.phy.freq_hopping import (
    BAND_2400,
    channel_to_freq,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Common SDR configuration
# ---------------------------------------------------------------------------

@dataclass
class SDRConfig:
    """SDR device configuration parameters (backend-agnostic).

    :ivar backend: Backend type ("uhd" / "pluto" / "mock").
    :ivar device_args: Device address arguments. UHD: e.g., "addr=192.168.10.2"; Pluto: e.g., "ip:192.168.2.1".
    :ivar channel_num: SLE RF channel number.
    :ivar band: Frequency band identifier ("2400" / "5100" / "5800").
    :ivar sample_rate_hz: Sample rate (Hz).
    :ivar rx_gain_db: Receive gain (dB).
    :ivar tx_gain_db: Transmit gain (dB).
    :ivar bandwidth_hz: Frontend analog filter bandwidth (Hz), 0 for automatic.
    :ivar rx_antenna: Receive antenna port name.
    :ivar tx_antenna: Transmit antenna port name.
    :ivar stream_timeout_s: Stream operation timeout (seconds).
    :ivar rx_buffer_size: Receive buffer size (number of samples).
    """

    backend: str = "mock"
    device_args: str = ""
    channel_num: int = 0
    band: str = BAND_2400
    sample_rate_hz: float = 1e6
    rx_gain_db: float = 30.0
    tx_gain_db: float = 20.0
    bandwidth_hz: float = 0.0
    rx_antenna: str = ""
    tx_antenna: str = ""
    stream_timeout_s: float = 3.0
    rx_buffer_size: int = 4096

    @property
    def center_freq_hz(self) -> float:
        """Compute center frequency (Hz) from channel number and band."""
        return channel_to_freq(self.channel_num, self.band) * 1e6


# ---------------------------------------------------------------------------
# SDR device abstract interface
# ---------------------------------------------------------------------------

class SDRDevice(ABC):
    """Abstract base class for SDR devices.

    All backends (UHD, Pluto, Mock) must implement this interface.
    """

    def __init__(self, config: SDRConfig):
        self._config = config

    @property
    def config(self) -> SDRConfig:
        return self._config

    @abstractmethod
    def configure(self) -> None:
        """Apply configuration parameters to the device."""

    @abstractmethod
    def set_frequency(self, freq_hz: float) -> None:
        """Set TX/RX center frequency."""

    @abstractmethod
    def set_sample_rate(self, rate_hz: float) -> None:
        """Set TX/RX sample rate."""

    @abstractmethod
    def set_rx_gain(self, gain_db: float) -> None:
        """Set receive gain."""

    @abstractmethod
    def set_tx_gain(self, gain_db: float) -> None:
        """Set transmit gain."""

    @abstractmethod
    def set_bandwidth(self, bw_hz: float) -> None:
        """Set frontend analog filter bandwidth."""

    def tune_channel(self, channel_num: int, band: str | None = None) -> None:
        """Switch to the specified SLE RF channel.

        :param channel_num: RF channel number.
        :param band: Band identifier, None to keep current configuration.
        """
        if band is not None:
            self._config.band = band
        self._config.channel_num = channel_num
        freq_hz = self._config.center_freq_hz
        self.set_frequency(freq_hz)
        logger.debug("Switched to channel %d, frequency %.1f MHz", channel_num, freq_hz / 1e6)

    @abstractmethod
    def transmit(self, samples: np.ndarray) -> int:
        """Transmit IQ samples.

        :param samples: Complex baseband samples, dtype=complex64.

        :returns: Actual number of transmitted samples.
        """

    @abstractmethod
    def receive(self, num_samps: int) -> np.ndarray:
        """Receive the specified number of IQ samples.

        :param num_samps: Number of samples to receive.

        :returns: Complex baseband sample array, dtype=complex64.
        """

    @abstractmethod
    def close(self) -> None:
        """Release device resources."""

    @abstractmethod
    def status_string(self) -> str:
        """Return a human-readable device status summary."""

    @property
    def is_mock(self) -> bool:
        """Whether hardware-free simulation mode is active."""
        return self._config.backend == "mock"


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def create_device(config: SDRConfig) -> SDRDevice:
    """Create the corresponding SDR device instance from configuration.

    :param config: SDR configuration, selecting the backend via the backend field.

    :returns: SDRDevice instance.
    """
    backend = config.backend.lower()

    if backend == "mock":
        from nearlink_sdr.phy.mock_backend import MockDevice
        return MockDevice(config)

    if backend == "uhd":
        from nearlink_sdr.phy.uhd_backend import UHDDevice
        return UHDDevice(config)

    if backend == "pluto":
        from nearlink_sdr.phy.pluto_backend import PlutoDevice
        return PlutoDevice(config)

    raise ValueError(f"Unsupported backend type: {backend!r}; options: mock, uhd, pluto")
