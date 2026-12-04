# Lab 3.2 Source Code

This directory contains the C source and build scripts for GPIO driver and SPI loopback testing on the **Orange Pi AI Pro development board**.

## Files

| File | Purpose |
|---|---|
| `gpio_toggle.c` | Configures physical pin 40 (wPi 25) as an output and toggles it at 10 µs intervals. Use an oscilloscope to measure the switching rate and signal quality. |
| `spi_loopback.c` | Sends an 8-byte test pattern on SPI0 and compares the received bytes to verify the MOSI and MISO paths. |
| `Makefile` | Builds both programs. |

## Prerequisites

1. Verify wiringOP is installed on the board by running `gpio readall`.
2. Verify the SPI0 device node with `ls -l /dev/spidev0.0`.

## Build

```bash
# Enter this directory
cd code

# Build both programs
make

# Or build each program separately
make gpio    # Build gpio_toggle
make spi     # Build spi_loopback
```

## Run

### 1. GPIO Driver Test

```bash
# Toggle every 10 us (50 kHz theoretical). Probe pin 40 with an oscilloscope.
sudo ./gpio_toggle

# Set the half-period in microseconds. At 500000 us (0.5 s), the LED blinks slowly.
sudo ./gpio_toggle 500000
```

### 2. SPI Loopback Test

```bash
# Run once per second. With pins 19 and 21 jumpered, expect [PASS].
sudo ./spi_loopback

# Run five tests, then exit and report the pass rate.
sudo ./spi_loopback 5
```

## Key Parameters

| Parameter | Value | Description |
|---|---|---|
| GPIO pin | Physical pin 40 / wPi 25 | GPIO output under test |
| GPIO half-period | 10 µs (default) | 50 kHz theoretical frequency. Adjust with the command-line argument. |
| SPI channel | 0 | SPI0 |
| SPI rate | 1,000,000 Hz (1 MHz) | Loopback test rate. Adjust the source macro as needed. |

## Related Files

- Lab instructions: `../lab3.2_cann_orange_pi_driver.ipynb`
- Reference solutions: `../answer/`
- Lab illustrations: `../images/`

> The code builds on the Lab 3.1 examples `spi_loopback.c` and `gpio_10us.c`. It adds command-line arguments, pass-rate reporting, configurable half-periods, and real-time priority handling.
