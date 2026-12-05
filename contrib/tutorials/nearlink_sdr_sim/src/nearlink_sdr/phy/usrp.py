"""USRP E310 hardware interface layer.

Wraps the UHD Python API to provide USRP device management, TX/RX stream interfaces,
and an integrated pipeline with existing PHY modules, optimized for the SparkLink SLE standard.

Hardware parameters (USRP E310 / AD9361):
- Frequency range: 70 MHz - 6 GHz
- Max bandwidth: 56 MHz
- ADC/DAC: 12-bit
- RX gain range: 0 - 76 dB
- TX gain range: 0 - 89.75 dB
- Antenna ports: TX/RX, RX2
"""

from __future__ import annotations

__all__ = [
    "DEFAULT_CPU_FORMAT",
    "DEFAULT_WIRE_FORMAT",
    "E310_ADC_BITS",
    "E310_BW_MAX_HZ",
    "E310_FREQ_MAX_HZ",
    "E310_FREQ_MIN_HZ",
    "E310_RX_GAIN_MAX",
    "E310_RX_GAIN_MIN",
    "E310_TX_GAIN_MAX",
    "E310_TX_GAIN_MIN",
    "SLE_BANDWIDTHS_MHZ",
    "RXStream",
    "SLETransceiver",
    "TXStream",
    "USRPConfig",
    "USRPDevice",
    "uhd_available",
]


import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from nearlink_sdr.phy.freq_hopping import (
    BAND_2400,
    channel_to_freq,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Conditional import of UHD -- dev/test environments may lack the UHD driver
# ---------------------------------------------------------------------------

try:
    import uhd
    _UHD_AVAILABLE = True
except ImportError:
    uhd = None  # type: ignore[assignment]
    _UHD_AVAILABLE = False


def uhd_available() -> bool:
    """Check whether the UHD driver is installed in the current environment."""
    return _UHD_AVAILABLE


# ---------------------------------------------------------------------------
# E310 hardware constants
# ---------------------------------------------------------------------------

E310_FREQ_MIN_HZ = 70e6
E310_FREQ_MAX_HZ = 6e9
E310_BW_MAX_HZ = 56e6
E310_RX_GAIN_MIN = 0.0
E310_RX_GAIN_MAX = 76.0
E310_TX_GAIN_MIN = 0.0
E310_TX_GAIN_MAX = 89.75
E310_ADC_BITS = 12

# Bandwidths supported by the SLE standard (MHz)
SLE_BANDWIDTHS_MHZ = (1.0, 2.0, 4.0)

# Default I/O formats
DEFAULT_CPU_FORMAT = "fc32"   # np.complex64
DEFAULT_WIRE_FORMAT = "sc16"  # 16-bit signed complex on wire


# ---------------------------------------------------------------------------
# Device configuration
# ---------------------------------------------------------------------------

@dataclass
class USRPConfig:
    """USRP device configuration parameters.

    :ivar device_args: UHD device address arguments; empty string for auto-discovery.
    :ivar channel_num: SLE RF channel number.
    :ivar band: Frequency band identifier ("2400" / "5100" / "5800").
    :ivar sample_rate_hz: Sample rate (Hz).
    :ivar rx_gain_db: Receive gain (dB).
    :ivar tx_gain_db: Transmit gain (dB).
    :ivar bandwidth_hz: Frontend analog filter bandwidth (Hz); 0 means unset.
    :ivar rx_antenna: Receive antenna port name.
    :ivar tx_antenna: Transmit antenna port name.
    :ivar clock_source: Reference clock source.
    :ivar time_source: PPS time source.
    :ivar cpu_format: Host-side sample format.
    :ivar wire_format: Over-the-wire sample format.
    :ivar num_recv_frames: Number of receive buffer frames; increasing reduces overflows.
    :ivar stream_timeout_s: Stream operation timeout (seconds).
    """
    device_args: str = ""
    channel_num: int = 0
    band: str = BAND_2400
    sample_rate_hz: float = 1e6
    rx_gain_db: float = 30.0
    tx_gain_db: float = 20.0
    bandwidth_hz: float = 0.0
    rx_antenna: str = "RX2"
    tx_antenna: str = "TX/RX"
    clock_source: str = "internal"
    time_source: str = "internal"
    cpu_format: str = DEFAULT_CPU_FORMAT
    wire_format: str = DEFAULT_WIRE_FORMAT
    num_recv_frames: int = 512
    stream_timeout_s: float = 3.0

    def __post_init__(self):
        self.validate()

    def validate(self):
        """Validate configuration parameter validity."""
        freq_hz = self.center_freq_hz
        if not (E310_FREQ_MIN_HZ <= freq_hz <= E310_FREQ_MAX_HZ):
            raise ValueError(
                f"Center frequency {freq_hz / 1e6:.1f} MHz exceeds E310 supported range "
                f"[{E310_FREQ_MIN_HZ / 1e6:.0f}, {E310_FREQ_MAX_HZ / 1e6:.0f}] MHz"
            )
        if not (E310_RX_GAIN_MIN <= self.rx_gain_db <= E310_RX_GAIN_MAX):
            raise ValueError(
                f"RX gain {self.rx_gain_db} dB out of range "
                f"[{E310_RX_GAIN_MIN}, {E310_RX_GAIN_MAX}]"
            )
        if not (E310_TX_GAIN_MIN <= self.tx_gain_db <= E310_TX_GAIN_MAX):
            raise ValueError(
                f"TX gain {self.tx_gain_db} dB out of range "
                f"[{E310_TX_GAIN_MIN}, {E310_TX_GAIN_MAX}]"
            )
        if self.sample_rate_hz <= 0 or self.sample_rate_hz > E310_BW_MAX_HZ:
            raise ValueError(
                f"Sample rate {self.sample_rate_hz / 1e6:.1f} MHz out of range "
                f"(0, {E310_BW_MAX_HZ / 1e6:.0f}] MHz"
            )

    @property
    def center_freq_hz(self) -> float:
        """Compute center frequency (Hz) from channel number and band."""
        return channel_to_freq(self.channel_num, self.band) * 1e6

    @property
    def bandwidth_mhz(self) -> float:
        """Bandwidth (MHz)."""
        return self.sample_rate_hz / 1e6


# ---------------------------------------------------------------------------
# Mock USRP -- for development and testing in hardware-free environments
# ---------------------------------------------------------------------------

class MockStreamCmd:
    """Mock uhd.types.StreamCMD."""
    def __init__(self, stream_mode):
        self.stream_mode = stream_mode
        self.stream_now = True
        self.num_samps = 0
        self.time_spec = None


class MockStreamMode:
    """Mock uhd.types.StreamMode."""
    start_cont = "start_cont"
    stop_cont = "stop_cont"
    num_done = "num_done"


class MockRXMetadata:
    """Mock uhd.types.RXMetadata."""
    def __init__(self):
        self.error_code = 0  # 0 = no error


class MockTXMetadata:
    """Mock uhd.types.TXMetadata."""
    def __init__(self):
        self.has_time_spec = False
        self.time_spec = None
        self.end_of_burst = False
        self.start_of_burst = False


class LoopbackBuffer:
    """TX→RX loopback buffer with optional channel impairments.

    Used in MockUSRP loopback mode to feed IQ samples transmitted by TX through a
    channel model into RX, enabling hardware-free end-to-end simulation.
    """

    def __init__(self, channel_model: object | None = None, seed: int = 42):
        self._buffer: list[np.ndarray] = []
        self._channel = channel_model
        self._rng = np.random.default_rng(seed)

    def push(self, samples: np.ndarray):
        """Write samples from the TX side."""
        sig = np.asarray(samples, dtype=np.complex64).ravel()
        if self._channel is not None:
            sig = np.asarray(self._channel.apply_awgn(sig), dtype=np.complex64)
        self._buffer.append(sig)

    def pull(self, n: int) -> np.ndarray:
        """Read up to n samples from the RX side."""
        if not self._buffer:
            return np.array([], dtype=np.complex64)
        head = self._buffer[0]
        if len(head) <= n:
            self._buffer.pop(0)
            return head
        out = head[:n]
        self._buffer[0] = head[n:]
        return out

    @property
    def available(self) -> int:
        return sum(len(b) for b in self._buffer)

    def clear(self):
        self._buffer.clear()


class MockStreamer:
    """Mock UHD TX/RX Streamer."""
    def __init__(
        self,
        direction: str = "rx",
        samps_per_buffer: int = 1000,
        loopback: LoopbackBuffer | None = None,
    ):
        self._direction = direction
        self._samps_per_buffer = samps_per_buffer
        self._running = False
        self._rng = np.random.default_rng(0)
        self._loopback = loopback

    def get_max_num_samps(self) -> int:
        return self._samps_per_buffer

    def issue_stream_cmd(self, cmd):
        if cmd.stream_mode == MockStreamMode.start_cont:
            self._running = True
        elif cmd.stream_mode == MockStreamMode.stop_cont:
            self._running = False

    def recv(self, buffer: np.ndarray, metadata, timeout: float = 3.0) -> int:
        """Mock receive: returns TX data in loopback mode, otherwise returns noise."""
        if not self._running:
            return 0
        n = min(buffer.shape[-1], self._samps_per_buffer)
        if self._loopback is not None and self._loopback.available > 0:
            data = self._loopback.pull(n)
            actual = len(data)
            if buffer.ndim == 2:
                buffer[0, :actual] = data
            else:
                buffer[:actual] = data
            return actual
        noise = (self._rng.standard_normal(n) +
                 1j * self._rng.standard_normal(n)).astype(np.complex64) * 0.01
        if buffer.ndim == 2:
            buffer[0, :n] = noise
        else:
            buffer[:n] = noise
        return n

    def send(self, buffer: np.ndarray, metadata, timeout: float = 3.0) -> int:
        """Mock transmit: writes to buffer in loopback mode, otherwise consumes directly."""
        data = buffer[0] if buffer.ndim == 2 else buffer
        if self._loopback is not None:
            self._loopback.push(data)
        return len(data)


class MockUSRP:
    """Mock uhd.usrp.MultiUSRP for hardware-free testing.

    Records parameters of all configuration calls and provides inspectable state.
    Supports loopback mode: TX data passes through an optional channel model into RX.
    """

    def __init__(self, args: str = "", loopback: LoopbackBuffer | None = None):
        self._args = args
        self._rx_rate = 1e6
        self._tx_rate = 1e6
        self._rx_freq = 2.402e9
        self._tx_freq = 2.402e9
        self._rx_gain = 30.0
        self._tx_gain = 20.0
        self._rx_bw = 0.0
        self._tx_bw = 0.0
        self._rx_antenna = "RX2"
        self._tx_antenna = "TX/RX"
        self._clock_source = "internal"
        self._time_source = "internal"
        self._call_log: list[tuple[str, dict]] = []
        self._loopback = loopback

    def _log(self, method: str, **kwargs):
        self._call_log.append((method, kwargs))

    def set_rx_rate(self, rate: float, chan: int = 0):
        self._log("set_rx_rate", rate=rate, chan=chan)
        self._rx_rate = rate

    def get_rx_rate(self, chan: int = 0) -> float:
        return self._rx_rate

    def set_tx_rate(self, rate: float, chan: int = 0):
        self._log("set_tx_rate", rate=rate, chan=chan)
        self._tx_rate = rate

    def get_tx_rate(self, chan: int = 0) -> float:
        return self._tx_rate

    def set_rx_freq(self, tune_request, chan: int = 0):
        self._log("set_rx_freq", freq=tune_request, chan=chan)
        if isinstance(tune_request, (int, float)):
            self._rx_freq = float(tune_request)
        else:
            self._rx_freq = float(tune_request)

    def get_rx_freq(self, chan: int = 0) -> float:
        return self._rx_freq

    def set_tx_freq(self, tune_request, chan: int = 0):
        self._log("set_tx_freq", freq=tune_request, chan=chan)
        if isinstance(tune_request, (int, float)):
            self._tx_freq = float(tune_request)
        else:
            self._tx_freq = float(tune_request)

    def get_tx_freq(self, chan: int = 0) -> float:
        return self._tx_freq

    def set_rx_gain(self, gain: float, chan: int = 0):
        self._log("set_rx_gain", gain=gain, chan=chan)
        self._rx_gain = gain

    def get_rx_gain(self, chan: int = 0) -> float:
        return self._rx_gain

    def set_tx_gain(self, gain: float, chan: int = 0):
        self._log("set_tx_gain", gain=gain, chan=chan)
        self._tx_gain = gain

    def get_tx_gain(self, chan: int = 0) -> float:
        return self._tx_gain

    def set_rx_bandwidth(self, bw: float, chan: int = 0):
        self._log("set_rx_bandwidth", bw=bw, chan=chan)
        self._rx_bw = bw

    def get_rx_bandwidth(self, chan: int = 0) -> float:
        return self._rx_bw

    def set_tx_bandwidth(self, bw: float, chan: int = 0):
        self._log("set_tx_bandwidth", bw=bw, chan=chan)
        self._tx_bw = bw

    def get_tx_bandwidth(self, chan: int = 0) -> float:
        return self._tx_bw

    def set_rx_antenna(self, ant: str, chan: int = 0):
        self._log("set_rx_antenna", ant=ant, chan=chan)
        self._rx_antenna = ant

    def get_rx_antenna(self, chan: int = 0) -> str:
        return self._rx_antenna

    def set_tx_antenna(self, ant: str, chan: int = 0):
        self._log("set_tx_antenna", ant=ant, chan=chan)
        self._tx_antenna = ant

    def get_tx_antenna(self, chan: int = 0) -> str:
        return self._tx_antenna

    def set_clock_source(self, source: str, mboard: int = 0):
        self._log("set_clock_source", source=source, mboard=mboard)
        self._clock_source = source

    def set_time_source(self, source: str, mboard: int = 0):
        self._log("set_time_source", source=source, mboard=mboard)
        self._time_source = source

    def get_mboard_name(self, mboard: int = 0) -> str:
        return "E310 (Mock)"

    def get_rx_stream(self, stream_args) -> MockStreamer:
        self._log("get_rx_stream", args=str(stream_args))
        return MockStreamer("rx", loopback=self._loopback)

    def get_tx_stream(self, stream_args) -> MockStreamer:
        self._log("get_tx_stream", args=str(stream_args))
        return MockStreamer("tx", loopback=self._loopback)

    def get_pp_string(self) -> str:
        return (
            f"MockUSRP E310\n"
            f"  RX: freq={self._rx_freq / 1e6:.1f} MHz, "
            f"rate={self._rx_rate / 1e6:.1f} Msps, "
            f"gain={self._rx_gain:.1f} dB\n"
            f"  TX: freq={self._tx_freq / 1e6:.1f} MHz, "
            f"rate={self._tx_rate / 1e6:.1f} Msps, "
            f"gain={self._tx_gain:.1f} dB"
        )


# ---------------------------------------------------------------------------
# USRP device management
# ---------------------------------------------------------------------------

class USRPDevice:
    """USRP E310 device manager.

    Wraps the UHD MultiUSRP object to provide device configuration and control
    interfaces required by the SLE standard. Automatically falls back to MockUSRP
    when hardware is unavailable.
    """

    def __init__(
        self,
        config: USRPConfig | None = None,
        use_mock: bool = False,
        loopback: LoopbackBuffer | None = None,
    ):
        """Initialize the USRP device.

        :param config: Device configuration; uses default config when None.
        :param use_mock: Force using MockUSRP.
        :param loopback: Loopback buffer, effective only in Mock mode.
        """
        self._config = config or USRPConfig()
        self._use_mock = use_mock or not _UHD_AVAILABLE

        if self._use_mock:
            self._usrp = MockUSRP(self._config.device_args, loopback=loopback)
            logger.info("Using MockUSRP (hardware-free mode)")
        else:
            dev_args = self._config.device_args
            if self._config.num_recv_frames > 0:
                sep = "," if dev_args else ""
                dev_args += f"{sep}num_recv_frames={self._config.num_recv_frames}"
            self._usrp = uhd.usrp.MultiUSRP(dev_args)
            logger.info("Connected to USRP: %s", self._usrp.get_mboard_name())

        self._configure()

    def _configure(self):
        """Apply USRPConfig parameters to the device."""
        cfg = self._config
        freq_hz = cfg.center_freq_hz

        # Clock and time synchronization sources
        self._usrp.set_clock_source(cfg.clock_source)
        self._usrp.set_time_source(cfg.time_source)

        # RX configuration
        self._usrp.set_rx_rate(cfg.sample_rate_hz)
        self._set_freq("rx", freq_hz)
        self._usrp.set_rx_gain(cfg.rx_gain_db)
        self._usrp.set_rx_antenna(cfg.rx_antenna)
        if cfg.bandwidth_hz > 0:
            self._usrp.set_rx_bandwidth(cfg.bandwidth_hz)

        # TX configuration
        self._usrp.set_tx_rate(cfg.sample_rate_hz)
        self._set_freq("tx", freq_hz)
        self._usrp.set_tx_gain(cfg.tx_gain_db)
        self._usrp.set_tx_antenna(cfg.tx_antenna)
        if cfg.bandwidth_hz > 0:
            self._usrp.set_tx_bandwidth(cfg.bandwidth_hz)

        logger.info("Device configuration complete: %s", self.status_string())

    def _set_freq(self, direction: str, freq_hz: float, chan: int = 0):
        """Set center frequency."""
        if self._use_mock:
            if direction == "rx":
                self._usrp.set_rx_freq(freq_hz, chan)
            else:
                self._usrp.set_tx_freq(freq_hz, chan)
        else:
            tune_req = uhd.libpyuhd.types.tune_request(freq_hz)
            if direction == "rx":
                self._usrp.set_rx_freq(tune_req, chan)
            else:
                self._usrp.set_tx_freq(tune_req, chan)

    def tune_channel(self, channel_num: int, band: str | None = None):
        """Switch to the specified SLE RF channel.

        :param channel_num: RF channel number.
        :param band: Band identifier, None to keep current configuration.
        """
        if band is not None:
            self._config.band = band
        self._config.channel_num = channel_num
        freq_hz = self._config.center_freq_hz
        self._set_freq("rx", freq_hz)
        self._set_freq("tx", freq_hz)
        logger.debug("Switched to channel %d, frequency %.1f MHz", channel_num, freq_hz / 1e6)

    def set_rx_gain(self, gain_db: float):
        """Set RX gain."""
        if not (E310_RX_GAIN_MIN <= gain_db <= E310_RX_GAIN_MAX):
            raise ValueError(f"RX gain {gain_db} dB out of range")
        self._config.rx_gain_db = gain_db
        self._usrp.set_rx_gain(gain_db)

    def set_tx_gain(self, gain_db: float):
        """Set TX gain."""
        if not (E310_TX_GAIN_MIN <= gain_db <= E310_TX_GAIN_MAX):
            raise ValueError(f"TX gain {gain_db} dB out of range")
        self._config.tx_gain_db = gain_db
        self._usrp.set_tx_gain(gain_db)

    def set_sample_rate(self, rate_hz: float):
        """Set TX/RX sample rate."""
        if rate_hz <= 0 or rate_hz > E310_BW_MAX_HZ:
            raise ValueError(f"Sample rate {rate_hz / 1e6:.1f} MHz out of range")
        self._config.sample_rate_hz = rate_hz
        self._usrp.set_rx_rate(rate_hz)
        self._usrp.set_tx_rate(rate_hz)

    @property
    def config(self) -> USRPConfig:
        return self._config

    @property
    def usrp(self):
        """Return the underlying UHD/Mock device object."""
        return self._usrp

    @property
    def is_mock(self) -> bool:
        return self._use_mock

    def status_string(self) -> str:
        """Return a human-readable device status summary."""
        cfg = self._config
        return (
            f"[{'Mock' if self._use_mock else 'HW'}] "
            f"CH{cfg.channel_num} ({cfg.band}) "
            f"Fc={cfg.center_freq_hz / 1e6:.1f}MHz "
            f"Rate={cfg.sample_rate_hz / 1e6:.1f}Msps "
            f"RXG={cfg.rx_gain_db:.1f}dB TXG={cfg.tx_gain_db:.1f}dB"
        )


# ---------------------------------------------------------------------------
# TX transmit stream
# ---------------------------------------------------------------------------

class TXStream:
    """USRP transmit stream interface.

    Manages the lifecycle of the TX streamer and provides frame-level transmission methods.
    """

    def __init__(self, device: USRPDevice):
        self._device = device
        self._streamer = None
        self._metadata = None

    def open(self):
        """Create TX streamer."""
        if self._device.is_mock:
            stream_args = "fc32"
        else:
            stream_args = uhd.usrp.StreamArgs(
                self._device.config.cpu_format,
                self._device.config.wire_format,
            )
            stream_args.channels = [0]
        self._streamer = self._device.usrp.get_tx_stream(stream_args)
        if self._device.is_mock:
            self._metadata = MockTXMetadata()
        else:
            self._metadata = uhd.types.TXMetadata()
        logger.debug("TX streamer created")

    def send(self, samples: np.ndarray) -> int:
        """Transmit one frame of IQ samples.

        :param samples: Complex baseband samples, dtype=complex64, shape (N,).

        :returns: Actual number of transmitted samples.
        """
        if self._streamer is None:
            raise RuntimeError("TX streamer is not open; please call open() first")

        samples = np.ascontiguousarray(samples.astype(np.complex64))
        self._metadata.start_of_burst = True
        self._metadata.end_of_burst = True

        n_sent = self._streamer.send(
            samples, self._metadata, self._device.config.stream_timeout_s
        )
        return n_sent

    def send_continuous(self, samples: np.ndarray, num_repeats: int = 1) -> int:
        """Transmit continuously, repeating the specified number of times.

        :param samples: Single-frame IQ samples.
        :param num_repeats: Number of repetitions.

        :returns: Total number of transmitted samples.
        """
        if self._streamer is None:
            raise RuntimeError("TX streamer is not open; please call open() first")

        samples = np.ascontiguousarray(samples.astype(np.complex64))
        total = 0
        for i in range(num_repeats):
            self._metadata.start_of_burst = (i == 0)
            self._metadata.end_of_burst = (i == num_repeats - 1)
            n = self._streamer.send(
                samples, self._metadata, self._device.config.stream_timeout_s
            )
            total += n
        return total

    def close(self):
        """Close TX streamer."""
        self._streamer = None
        self._metadata = None
        logger.debug("TX streamer closed")


# ---------------------------------------------------------------------------
# RX receive stream
# ---------------------------------------------------------------------------

class RXStream:
    """USRP receive stream interface.

    Manages the lifecycle of the RX streamer and provides fixed-count and continuous receive methods.
    """

    def __init__(self, device: USRPDevice):
        self._device = device
        self._streamer = None
        self._metadata = None
        self._recv_buffer = None
        self._running = False

    def open(self, samps_per_buffer: int = 1000):
        """Create RX streamer and allocate receive buffer.

        :param samps_per_buffer: Buffer size per recv call.
        """
        if self._device.is_mock:
            stream_args = "fc32"
        else:
            stream_args = uhd.usrp.StreamArgs(
                self._device.config.cpu_format,
                self._device.config.wire_format,
            )
            stream_args.channels = [0]
        self._streamer = self._device.usrp.get_rx_stream(stream_args)
        if self._device.is_mock:
            self._metadata = MockRXMetadata()
        else:
            self._metadata = uhd.types.RXMetadata()
        max_samps = self._streamer.get_max_num_samps()
        buf_size = min(samps_per_buffer, max_samps)
        self._recv_buffer = np.zeros((1, buf_size), dtype=np.complex64)
        logger.debug("RX streamer created, buffer %d samples", buf_size)

    def recv_num_samps(self, num_samps: int) -> np.ndarray:
        """Receive the specified number of samples.

        :param num_samps: Number of samples to receive.

        :returns: Complex baseband sample array, shape (num_samps,), dtype=complex64.
        """
        if self._streamer is None:
            raise RuntimeError("RX streamer is not open; please call open() first")

        # Start continuous stream
        if self._device.is_mock:
            stream_cmd = MockStreamCmd(MockStreamMode.start_cont)
        else:
            stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        stream_cmd.stream_now = True
        self._streamer.issue_stream_cmd(stream_cmd)

        samples = np.zeros(num_samps, dtype=np.complex64)
        collected = 0

        while collected < num_samps:
            n_recv = self._streamer.recv(
                self._recv_buffer, self._metadata,
                self._device.config.stream_timeout_s,
            )
            if n_recv == 0:
                break
            n_copy = min(n_recv, num_samps - collected)
            samples[collected:collected + n_copy] = self._recv_buffer[0, :n_copy]
            collected += n_copy

        # Stop stream
        if self._device.is_mock:
            stop_cmd = MockStreamCmd(MockStreamMode.stop_cont)
        else:
            stop_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
        self._streamer.issue_stream_cmd(stop_cmd)

        return samples[:collected]

    def start_continuous(self):
        """Start continuous receive mode."""
        if self._streamer is None:
            raise RuntimeError("RX streamer is not open; please call open() first")
        if self._device.is_mock:
            stream_cmd = MockStreamCmd(MockStreamMode.start_cont)
        else:
            stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        stream_cmd.stream_now = True
        self._streamer.issue_stream_cmd(stream_cmd)
        self._running = True

    def recv_once(self) -> np.ndarray:
        """Receive one buffer of samples in continuous mode.

        :returns: Received samples; length may be smaller than buffer size.
        """
        if not self._running:
            raise RuntimeError("Continuous receive is not started; please call start_continuous() first")
        n = self._streamer.recv(
            self._recv_buffer, self._metadata,
            self._device.config.stream_timeout_s,
        )
        return self._recv_buffer[0, :n].copy()

    def stop_continuous(self):
        """Stop continuous receive."""
        if self._running:
            if self._device.is_mock:
                stop_cmd = MockStreamCmd(MockStreamMode.stop_cont)
            else:
                stop_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
            self._streamer.issue_stream_cmd(stop_cmd)
            self._running = False

    def close(self):
        """Close RX streamer."""
        self.stop_continuous()
        self._streamer = None
        self._metadata = None
        self._recv_buffer = None
        logger.debug("RX streamer closed")


# ---------------------------------------------------------------------------
# SLE transceiver Pipeline
# ---------------------------------------------------------------------------

class SLETransceiver:
    """SparkLink SLE real-time transceiver Pipeline.

    Integrates the USRP device with PHY modulation/demodulation modules to provide
    frame-level transmit and receive capabilities. Supports frequency hopping.
    """

    def __init__(self, device: USRPDevice):
        self._device = device
        self._tx_stream = TXStream(device)
        self._rx_stream = RXStream(device)
        self._is_open = False

    def open(self, rx_buf_size: int = 1000):
        """Initialize TX/RX streams."""
        self._tx_stream.open()
        self._rx_stream.open(samps_per_buffer=rx_buf_size)
        self._is_open = True
        logger.info("SLE transceiver Pipeline is ready")

    def transmit_iq(self, iq_samples: np.ndarray) -> int:
        """Transmit pre-modulated IQ samples.

        :param iq_samples: Complex baseband signal.

        :returns: Actual number of transmitted samples.
        """
        if not self._is_open:
            raise RuntimeError("Pipeline is not open")
        return self._tx_stream.send(iq_samples)

    def receive_iq(self, num_samps: int) -> np.ndarray:
        """Receive the specified number of IQ samples.

        :param num_samps: Number of samples to receive.

        :returns: Received complex baseband signal.
        """
        if not self._is_open:
            raise RuntimeError("Pipeline is not open")
        return self._rx_stream.recv_num_samps(num_samps)

    def transmit_frame(
        self,
        frame_bits: np.ndarray,
        modulate_fn: Callable[[np.ndarray], np.ndarray],
    ) -> int:
        """Modulate and transmit a frame.

        :param frame_bits: Frame bit sequence.
        :param modulate_fn: Modulation function taking a bit array and returning IQ samples.

        :returns: Actual number of transmitted samples.
        """
        iq = modulate_fn(frame_bits)
        return self.transmit_iq(iq)

    def receive_frame(
        self,
        num_samps: int,
        demodulate_fn: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """Receive and demodulate a frame.

        :param num_samps: Number of samples to receive.
        :param demodulate_fn: Demodulation function taking IQ samples and returning a bit array.

        :returns: Demodulated bit sequence.
        """
        iq = self.receive_iq(num_samps)
        return demodulate_fn(iq)

    def hop_and_transmit(
        self,
        channel_num: int,
        iq_samples: np.ndarray,
        band: str | None = None,
    ) -> int:
        """Frequency hop and transmit.

        :param channel_num: Target channel number.
        :param iq_samples: IQ samples to transmit.
        :param band: Band identifier, None to keep current configuration.

        :returns: Actual number of transmitted samples.
        """
        self._device.tune_channel(channel_num, band)
        return self.transmit_iq(iq_samples)

    def hop_and_receive(
        self,
        channel_num: int,
        num_samps: int,
        band: str | None = None,
    ) -> np.ndarray:
        """Frequency hop and receive.

        :param channel_num: Target channel number.
        :param num_samps: Number of samples to receive.
        :param band: Band identifier, None to keep current configuration.

        :returns: Received IQ samples.
        """
        self._device.tune_channel(channel_num, band)
        return self.receive_iq(num_samps)

    def close(self):
        """Close all TX/RX streams."""
        self._tx_stream.close()
        self._rx_stream.close()
        self._is_open = False
        logger.info("SLE transceiver Pipeline closed")

    @property
    def device(self) -> USRPDevice:
        return self._device

    @property
    def is_open(self) -> bool:
        return self._is_open
