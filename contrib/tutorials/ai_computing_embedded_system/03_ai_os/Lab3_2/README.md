# Lab 3.2. Orange Pi GPIO Driver and SPI Loopback Testing

> **Platform**: Orange Pi AI Pro development board
> **Topic**: GPIO driver development and SPI loopback testing on Orange Pi AI Pro

Develop a GPIO driver and perform an SPI loopback test on the Orange Pi AI Pro. Use wiringOP to communicate with peripherals and parse the protocol.

## Notebook

- [lab3.2_orange_pi_driver.ipynb](./lab3.2_orange_pi_driver.ipynb)

## Dependencies

This lab uses **wiringOP**. The board image usually includes source under `/usr/src`, where you can build and install it. If the source is absent, use one of the following methods:

**Option 1. Download the archive (recommended)**

```bash
wget -O wiringOP.zip https://www.qmpan.com/f/L1Jptr/wiringOP.zip
unzip wiringOP.zip
cd wiringOP
sudo ./build
```

**Option 2. Clone the source repository**

```bash
git clone https://gitcode.com/orangepi/wiringOP.git
cd wiringOP
sudo ./build
```

> Obtain and install wiringOP using one of the methods above. The repository no longer bundles `wiringOP.zip`.
