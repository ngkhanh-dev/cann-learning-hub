/*
 * gpio_toggle.c -- GPIO Driver Test Program
 *
 * Description:
 *   1. Performs GPIO output driver testing on the Orange Pi AI Pro board
 *      using the wiringOP library;
 *   2. Configures physical pin 40 (wPi number 25) as output mode and toggles
 *      its logic level with a 10 us half-period for oscilloscope measurement
 *      of GPIO toggle rate and signal integrity;
 *   3. Elevates process priority (SCHED_FIFO + nice=-20) to reduce OS
 *      scheduling jitter and maintain a stable waveform period;
 *   4. Increasing the delayMicroseconds argument (e.g., to 500000) slows down
 *      the exact same GPIO toggling mechanism to produce an LED blinking
 *      effect, demonstrating "one low-level mechanism, multiple upper-layer
 *      applications".
 *
 * Hardware Wiring:
 *   - Connect the oscilloscope probe to physical pin 40 (wPi 25), and GND to
 *     any GND pin on the development board;
 *   - For LED blinking, connect an LED in series with a 330 Ohm current-limiting
 *     resistor between pin 40 and GND.
 *
 * Build and Run (on the Orange Pi development board):
 *   gcc gpio_toggle.c -o gpio_toggle -lwiringPi
 *   sudo ./gpio_toggle
 *
 * File location: code/gpio_toggle.c
 */

#include <wiringPi.h>
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>

/* Physical pin 40 = wPi number 25 = GPIO7_05 (global GPIO number 229 = 7*32+5) */
#define PIN             25
/* Default toggle half-period (microseconds); 10 us corresponds to a theoretical 50 kHz */
#define DEFAULT_HALF_US 10

/* Elevate process priority to reduce scheduling jitter */
static void set_realtime_priority(void)
{
    setpriority(PRIO_PROCESS, 0, -20);
    struct sched_param param;
    param.sched_priority = sched_get_priority_max(SCHED_FIFO);
    if (sched_setscheduler(0, SCHED_FIFO, &param) != 0) {
        perror("sched_setscheduler");
    }
}

int main(int argc, char *argv[])
{
    int half_us = DEFAULT_HALF_US;

    /* Command-line argument sets half-period (us) to switch between high-speed toggle and LED blink */
    if (argc >= 2) {
        half_us = atoi(argv[1]);
        if (half_us <= 0) {
            half_us = DEFAULT_HALF_US;
        }
    }

    /* Initialize wiringOP (wPi pin numbering scheme) */
    if (wiringPiSetup() == -1) {
        printf("wiringPi initialization failed!\n");
        return 1;
    }

    /* Configure pin as output mode */
    pinMode(PIN, OUTPUT);

    /* Elevate real-time priority */
    set_realtime_priority();

    printf("GPIO Driver Test Program\n");
    printf("  Physical pin:    40 (wPi %d)\n", PIN);
    printf("  Half-period:     %d us\n", half_us);
    printf("  Theoretical freq: %.2f kHz\n", 1000.0 / (2.0 * half_us));
    printf("  Press Ctrl+C to stop\n\n");

    /* Main loop: periodically toggle logic level */
    while (1) {
        digitalWrite(PIN, HIGH);
        delayMicroseconds(half_us);

        digitalWrite(PIN, LOW);
        delayMicroseconds(half_us);
    }

    return 0;
}
