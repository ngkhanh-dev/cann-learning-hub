# Lab 3.2 Reference Solutions

Use these reference solutions and expected outputs to check your work after completing the Orange Pi GPIO driver and SPI loopback lab.

## Files

| File | Contents |
|---|---|
| `README.md` | Overview of the reference material and verification criteria |
| `spi_loopback_output.md` | Expected SPI loopback output with and without a jumper |
| `gpio_toggle_output.md` | Expected GPIO test output and oscilloscope measurements |
| `lab_report_key_points.md` | Lab report points for the discussion questions in Section 4 |

## Task Dependencies

```
Task 1: Verify SPI0 with the system tool spidev_test (no additional dependencies)
  ▼
Task 2: Install the wiringOP library once
  ▼
Task 3: Run the wiringOP examples (spi_loopback.c and gpio_toggle.c)
```

## Verification Checklist

### Task 1. Verify SPI0 with the system tool
- Run `sudo spidev_test -D /dev/spidev0.0`. Transmitted and received bytes differ before pins 19 and 21 are jumpered and match afterward.

### Task 2. Install wiringOP
- `gpio readall` lists the pin mapping, including SPI0_SD0(19), SPI0_SDI(21), SPI0_CLK(23), and SPI0_CS(24).
- Installing wiringOP makes the library available for all pins. Pin directions are configured separately.

### Task 3. Run the wiringOP examples
- `spi_loopback` reports `[FAIL]` without a jumper. With pins 19 and 21 jumpered, it reports `[PASS]` with a 100% pass rate.
- With `gpio_toggle`, the oscilloscope shows a square wave with sharp edges on pin 40 (GPIO7_05 / wPi 25). The configured half-period is 10 µs and the observed frequency is about 45–48 kHz.
- `gpio_toggle 500000` makes an LED blink slowly: 0.5 s on and 0.5 s off.
- Physical pin 40 maps to GPIO7_05 and wPi 25 (`pinToGpio_AIPRO[25]=229=7*32+5`). The program sets the direction with `pinMode(25, OUTPUT)`, equivalent to `gpio mode 25 out`.
