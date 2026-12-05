/*
 * spi_loopback.c -- SPI0 Loopback Test Program
 *
 * Description:
 *   1. Performs a loopback self-test on the Orange Pi SPI0 channel using
 *      wiringOP's SPI hardware control interface;
 *   2. Transmits 8 bytes of incrementing test data (00 01 02 ... 07),
 *      simultaneously receives, and compares byte-by-byte;
 *   3. Accepts an optional command-line argument to specify the number of
 *      test iterations; by default, loops continuously once per second;
 *   4. After shorting MOSI (physical pin 19) to MISO (physical pin 21),
 *      transmitted and received data should match identically, indicating
 *      a passing loopback test. When not shorted, MISO floats and random
 *      values are received, which is expected.
 *
 * Hardware Wiring:
 *   - Loopback jumper: connect physical pin 19 (MOSI) to pin 21 (MISO)
 *     using a jumper wire;
 *   - Other SPI0 signals: SCLK = pin 23, CS = pin 24 (enabled by default).
 *
 * Build and Run (on the Orange Pi development board):
 *   gcc spi_loopback.c -o spi_loopback -lwiringPi
 *   sudo ./spi_loopback            # Continuous loopback test
 *   sudo ./spi_loopback 5          # Run 5 iterations and exit
 *
 * File location: code/spi_loopback.c
 */

#include <wiringPiSPI.h>
#include <wiringPi.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>

/* SPI0 channel number (fixed to 0) */
#define SPI_CHANNEL 0
/* SPI clock speed (Hz; up to 50 MHz supported, 1 MHz recommended for loopback) */
#define SPI_SPEED   1000000
/* Test data buffer length (bytes) */
#define BUF_SIZE    8

int main(int argc, char *argv[])
{
    int max_count = 0;   /* 0 means continuous loop */
    if (argc >= 2) {
        max_count = atoi(argv[1]);
    }

    /* Initialize wiringPi */
    if (wiringPiSetup() == -1) {
        printf("wiringPi initialization failed!\n");
        return 1;
    }

    /* Initialize SPI0 */
    int fd = wiringPiSPISetup(SPI_CHANNEL, SPI_SPEED);
    if (fd == -1) {
        printf("SPI0 initialization failed!\n");
        return 1;
    }

    printf("SPI0 Loopback Test Program\n");
    printf("  Channel: %d\n", SPI_CHANNEL);
    printf("  Speed:   %d Hz (%.1f MHz)\n", SPI_SPEED, (float)SPI_SPEED / 1000000);
    printf("  Wiring:  Physical pin 19 (MOSI) <-> Physical pin 21 (MISO)\n");
    printf("  Press Ctrl+C to stop testing\n\n");

    /* Transmit buffer: initialize test data 0x00, 0x01, ..., 0x07 */
    uint8_t tx_buf[BUF_SIZE];
    for (int i = 0; i < BUF_SIZE; i++) {
        tx_buf[i] = (uint8_t)i;
    }

    int test_count = 0;
    int pass_count = 0;

    while (1) {
        /* Receive buffer: wiringPiSPIDataRW performs full-duplex transfer in-place */
        uint8_t rx_buf[BUF_SIZE];
        memcpy(rx_buf, tx_buf, BUF_SIZE);

        /* Execute SPI full-duplex transfer (core function) */
        wiringPiSPIDataRW(SPI_CHANNEL, rx_buf, BUF_SIZE);

        test_count++;
        printf("=== Test #%d ===\n", test_count);
        printf("TX: ");
        for (int i = 0; i < BUF_SIZE; i++) {
            printf("%02X ", tx_buf[i]);
        }
        printf("\nRX: ");
        for (int i = 0; i < BUF_SIZE; i++) {
            printf("%02X ", rx_buf[i]);
        }

        /* Compare byte-by-byte to determine whether loopback passed */
        int success = (memcmp(tx_buf, rx_buf, BUF_SIZE) == 0);
        if (success) {
            pass_count++;
            printf("  [PASS] Data matched\n\n");
        } else {
            printf("  [FAIL] Data mismatch\n\n");
        }

        /* Print summary statistics and exit once target count is reached */
        if (max_count > 0 && test_count >= max_count) {
            printf("Test completed: %d total, %d passed, pass rate %.1f%%\n",
                   test_count, pass_count,
                   100.0 * pass_count / test_count);
            break;
        }

        sleep(1);
    }

    return 0;
}
