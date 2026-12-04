# Expected GPIO Driver Test Output

Source: `code/gpio_toggle.c`

## Case 1. Fast Switching with the Default 10 µs Half-Period

Command: `sudo ./gpio_toggle`

Console output (English translation):

```
GPIO driver test
  Physical pin: 40 (wPi 25)
  Half-period:  10 us
  Theoretical frequency: 50.00 kHz
  Press Ctrl+C to stop
```

Oscilloscope readings (probe at physical pin 40 and ground at board GND):

| Observation | Expected Result |
|---|---|
| Waveform | Regular square wave with sharp edges |
| Voltage swing | Full swing from 0 to 3.3 V |
| Period | About 20 µs (10 µs half-period) |
| Measured frequency | About 45–48 kHz, slightly below the theoretical 50 kHz because of digitalWrite overhead |
| Period stability | Consistent periods without noticeable jitter after raising SCHED_FIFO priority |

> The measured GPIO waveform shows clean switching and adequate signal quality for the timing exercise.

## Case 2. Slower Switching for an LED

Command: `sudo ./gpio_toggle 500000` (500000 µs = 0.5 s half-period)

Console output (English translation):

```
GPIO driver test
  Physical pin: 40 (wPi 25)
  Half-period:  500000 us
  Theoretical frequency: 0.00 kHz
  Press Ctrl+C to stop
```

Connect an LED and 330 Ω resistor in series between pin 40 and GND. The LED turns on for 0.5 seconds and off for 0.5 seconds, a 1 Hz blink.

> Changing the half-period lets the same GPIO switching mechanism produce either a fast clock-like waveform or a slow LED blink.
