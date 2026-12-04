# Expected SPI Loopback Test Output

Source: `code/spi_loopback.c`
Command: `sudo ./spi_loopback 3` (exits after three tests)

## Case 1. MOSI and MISO Disconnected

With MISO floating, the received values are unpredictable. The console output below is translated into English:

```
SPI0 loopback test
  Channel: 0
  Speed:   1000000 Hz (1.0 MHz)
  Wiring:  Physical pin 19 (MOSI) <-> physical pin 21 (MISO)
  Press Ctrl+C to stop testing

=== Test 1 ===
Sent:     00 01 02 03 04 05 06 07
Received: A3 5C 1F 88 42 7B 0E D9  [FAIL] Bytes differ

=== Test 2 ===
Sent:     00 01 02 03 04 05 06 07
Received: 12 6E 90 33 0F 55 AA C7  [FAIL] Bytes differ

=== Test 3 ===
Sent:     00 01 02 03 04 05 06 07
Received: 7D 21 B4 09 66 3A FE 51  [FAIL] Bytes differ

Completed: 3 tests, 0 passed, 0.0% pass rate
```

> An unconnected MISO input can read varying levels, so mismatched bytes are expected in this case.

## Case 2. MOSI (Pin 19) Jumpered to MISO (Pin 21)

With a jumper wire, each transmitted bit loops back to MISO. The received bytes match the transmitted bytes:

```
SPI0 loopback test
  Channel: 0
  Speed:   1000000 Hz (1.0 MHz)
  Wiring:  Physical pin 19 (MOSI) <-> physical pin 21 (MISO)
  Press Ctrl+C to stop testing

=== Test 1 ===
Sent:     00 01 02 03 04 05 06 07
Received: 00 01 02 03 04 05 06 07  [PASS] Bytes match

=== Test 2 ===
Sent:     00 01 02 03 04 05 06 07
Received: 00 01 02 03 04 05 06 07  [PASS] Bytes match

=== Test 3 ===
Sent:     00 01 02 03 04 05 06 07
Received: 00 01 02 03 04 05 06 07  [PASS] Bytes match

Completed: 3 tests, 3 passed, 100.0% pass rate
```

> A matching loopback validates the path through the SPI0 controller, pin multiplexing, device node, and library calls.
