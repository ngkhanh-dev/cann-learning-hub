# Makefile -- Build script for GPIO driver and SPI loopback test programs
#
# Usage (on the Orange Pi development board, inside the code/ directory):
#   make            # Build all programs
#   make gpio       # Build only the GPIO driver test program
#   make spi        # Build only the SPI loopback test program
#   make clean      # Clean build artifacts
#
# Dependency: wiringOP must be installed first (see Lab Instructions, Task 2)

CC      = gcc
CFLAGS  = -Wall -O2
LDFLAGS = -lwiringPi

TARGETS = gpio_toggle spi_loopback

all: $(TARGETS)

gpio: gpio_toggle.c
	$(CC) $(CFLAGS) -o gpio_toggle gpio_toggle.c $(LDFLAGS)

spi: spi_loopback.c
	$(CC) $(CFLAGS) -o spi_loopback spi_loopback.c $(LDFLAGS)

gpio_toggle: gpio_toggle.c
	$(CC) $(CFLAGS) -o gpio_toggle gpio_toggle.c $(LDFLAGS)

spi_loopback: spi_loopback.c
	$(CC) $(CFLAGS) -o spi_loopback spi_loopback.c $(LDFLAGS)

clean:
	rm -f $(TARGETS)

.PHONY: all gpio spi clean
