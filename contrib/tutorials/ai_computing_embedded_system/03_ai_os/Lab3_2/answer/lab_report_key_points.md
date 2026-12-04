# Lab Report Reference Notes

These notes provide reference answers for the discussion questions in Section 4 of the embedded driver lab manual.

## Question 1. Why Start with SPI Loopback? Does It Require wiringOP?

Task 1 uses the built-in `spidev_test` utility, which accesses the kernel character device `/dev/spidev0.0` directly.

This verifies the SPI0 controller, pin multiplexing, and device node with minimal dependencies. Confirming that path first helps isolate failures before adding a library, application, or peripheral.

Task 1 checks SPI0 through the system tool. Task 3 checks the same channel through the lab's `spi_loopback.c` application and wiringOP.

## Question 2. How Do wiringOP and libgpiod Differ?

- **wiringOP** wraps register operations in functions such as `digitalWrite` and `wiringPiSPISetupMode`. Its wiringPi-compatible interface suits rapid prototyping.
- **libgpiod** uses the Linux GPIO character device interface (`/dev/gpiochipN`) and supports portable, maintainable GPIO applications.

The lab uses wiringOP for its SPI wrappers and low-overhead GPIO operations. A project requiring portable GPIO access can use libgpiod.

## Question 3. The Manual Uses GPIO7_02. How Is GPIO7_05 Configured?

Library setup and pin direction are configured at different levels:

| Level | What It Does | Where It Happens |
|---|---|---|
| Library installation | Makes wiringOP available for all supported pins | Run `./build install` once in Task 2 |
| Pin configuration | Selects input or output for an individual pin | The Task 3 program calls `pinMode()` at runtime |

- The manual's `gpio mode 2 out` example targets pin 7 / GPIO7_02 / wPi 2.
- The lab uses physical pin 40 = GPIO7_05 = wPi 25 (`pinToGpio_AIPRO[25]=229=7*32+5`).
- `wiringPiSetup()` initializes the mapping and register access.
- `pinMode(25, OUTPUT)` sets direction at runtime. It is equivalent to `gpio mode 25 out`.

## Question 3 (Continued). Why Is the Measured Switching Frequency Below the Theoretical Value?

The `digitalWrite` call adds overhead, and `delayMicroseconds` has finite timing precision. The measured 45–48 kHz is therefore slightly below the theoretical 50 kHz. With `SCHED_FIFO` and `nice=-20`, higher scheduling priority can reduce jitter.

## Question 4. What Do Slow LED Blinking and Controller Communication Have in Common?

Both depend on controlling or sampling GPIO or SPI signal levels over time. Controller communication samples levels against a clock. LED blinking writes a level at regular intervals. The half-period argument to `gpio_toggle.c` lets the same program perform rapid switching or slow blinking.

## Screenshots for the Report

1. SPI loopback without a jumper: `[FAIL]` and mismatched bytes.
2. SPI loopback with a jumper: `[PASS]` and matching bytes.
3. The `gpio readall` pin mapping table.
4. The GPIO oscilloscope trace (about 10 µs half-period in the default setup).
5. The LED blinking at the lower rate.
