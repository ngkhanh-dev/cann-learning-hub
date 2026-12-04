# Lab 1.2. Flashing and Booting the Orange Pi AI Pro: Extension Exercise Solutions

## 1. Multiple-Choice Questions

### 1. Which medium boots when BOOT1 and BOOT2 are both set to the right?

**Answer: B. TF card**

**Explanation:** The board boots from the TF (microSD) card when both switches are right. This is the lab's default. The switch combinations are:

| BOOT1 | BOOT2 | Boot Device |
|---|---|---|
| Left | Left | Unused |
| Right | Left | SATA SSD or NVMe SSD |
| Left | Right | eMMC |
| **Right** | **Right** | **TF card** |

---

### 2. What should you do if Windows asks to format the disk after flashing?

**Answer: B. Select Cancel.**

**Explanation:** The TF card now contains Linux partitions, such as ext4, which Windows may not recognize. Cancel the prompt. Formatting would overwrite the flashed image and could prevent the board from booting.

---

### 3. How do you apply a change to the boot switches?

**Answer: C. Disconnect and reconnect power.**

**Explanation:** The hardware reads the boot selection at power-on. Disconnect and reconnect the USB Type-C power cable after changing the switches. The Reset button and the `reboot` command restart the board without reapplying the power-on switch selection.

---

### 4. What is the default SSH password on the Orange Pi AI Pro lab image?

**Answer: D. Mind@123**

**Explanation:** The official Linux image used in the lab provides these defaults:
- `root`: `Mind@123`
- `HwHiAiUser`: `Mind@123`

These defaults apply to the original image. If login fails, verify the image, account, network connection, and board IP address.

---

### 5. How do you flash eMMC or an SSD?

**Answer: B. Boot through a TF card and flash the target from the board.**

**Explanation:** A PC can flash a TF card through a card reader. In this workflow the board's internal eMMC or SSD is flashed from Linux:
1. Flash the Linux image to a TF card.
2. Boot the board from the TF card.
3. Run balenaEtcher on the board and write the image to eMMC (`/dev/mmcblk0`) or NVMe SSD (`/dev/nvme0n1`).
4. Set the boot switches for the target device and power-cycle the board.

---

## 2. True or False

### 6. balenaEtcher can flash a compressed `.img.xz` image directly.

**Answer: True.**

**Explanation:** balenaEtcher decompresses `.img.xz` during flashing. Win32 Disk Imager requires a separately extracted `.img` file.

---

### 7. Software controls the green LED next to the shutdown button.

**Answer: False.**

**Explanation:** The LED next to the shutdown button is a hardware-controlled power indicator. It lights when the board receives USB Type-C power. Software controls the other green LED, between MIPI LCD and CAMERA0, through GPIO4_19.

---

### 8. Editing `/etc/network/interfaces` is the recommended way to connect to Wi-Fi.

**Answer: False.**

**Explanation:** Use the image's NetworkManager interface, through `nmcli` or `nmtui`, to configure Wi-Fi. For example:
```bash
sudo nmcli dev wifi connect wifi_name password wifi_passwd
```

---

### 9. The debug serial terminal must use 115200 baud.

**Answer: True.**

**Explanation:** The board uses uart0 as its debug serial port. In MobaXterm or PuTTY, select 115200 baud and no flow control.

---

### 10. The Orange Pi AI Pro's Ascend processor provides 8 TOPS of INT8 compute.

**Answer: True.**

**Explanation:** The Ascend 310B4 on the board described in the lab provides 8 TOPS at INT8 and 4 TFLOPS at FP16. It can run edge inference workloads such as image classification and object detection.

---

## 3. Short-Answer Questions

### 11. Why does flashing eMMC or SSD require booting the board from a TF card first?

**Answer**

The eMMC and SSD connect internally to the board. A PC can access TF sectors through a card reader, but the board's embedded storage is reached from Linux on the board:

1. **Interfaces.** The TF reader exposes a USB mass-storage device. The board connects eMMC over MMC and its NVMe SSD over PCIe.

2. **Flashing path.** This workflow uses the board itself to access those devices.

3. **Procedure.** Boot Linux from a TF card. Identify eMMC and SSD as `/dev/mmcblk0` and `/dev/nvme0n1`, respectively, then use the onboard balenaEtcher to flash the chosen device.

---

### 12. Why does a switch change require a power cycle?

**Answer**

1. **Sampling.** At power-on, the boot hardware samples the switch levels and selects the startup medium for the boot program.

2. **Reset.** The Reset button restarts the SoC without removing power and retains the latched boot selection.

3. **Power cycle.** Disconnecting and reconnecting power makes the boot hardware sample the new switch positions.

Apply changes by power-cycling the board after setting the switches.

---

### 13. How do the two onboard LEDs help diagnose power and kernel startup?

**Answer**

Use the two green LEDs as an initial check:

| LED | Controlled By | Meaning |
|---|---|---|
| Near the shutdown button | Hardware power indicator | **On**: USB Type-C power is present. **Off**: Board is unpowered or power has failed. |
| Between MIPI LCD and CAMERA0 | Software through GPIO4_19 | **On**: Linux started and loaded the device-tree configuration. **Off**: The kernel may not have started successfully. |

Interpret the combination as follows:
- **Both off**: Check power.
- **Only the power LED is on**: Check the boot switches, TF card insertion, and flashed image.
- **Both on**: Power and kernel startup are indicated. Check application access separately.

---

### 14. How can you access Linux on the board without an HDMI display?

**Answer**

Use one of these methods:

1. **SSH**:
   - Connect the board and computer to the same LAN over Ethernet.
   - Find the board's IP in the router interface. The device name is usually `orangepiaipro`.
   - Run `ssh root@<BOARD_IP>` or `ssh HwHiAiUser@<BOARD_IP>` on the computer.
   - Enter the image's default password, `Mind@123`.

2. **Debug serial port**:
   - **Micro USB (recommended)**: Connect the board and PC with a Micro USB data cable. Set MobaXterm on Windows or PuTTY on Ubuntu to 115200 baud.
   - **40-pin header**: Use a 3.3 V USB-to-TTL adapter on uart0 (pin 8 TX, pin 10 RX) at 115200 baud.

3. **Wi-Fi after initial access**:
   - Connect the antenna, sign in over SSH or serial, and configure Wi-Fi with `nmcli`.
   - Once connected, use SSH over Wi-Fi.

---

### 15. How do the flashing procedures differ for TF, eMMC, and SSD?

**Answer**

| Property | TF Card | eMMC | NVMe SSD |
|---|---|---|---|
| **Direct PC flashing** | Yes, with a card reader | No | No |
| **Tool** | Win32 Disk Imager or balenaEtcher | balenaEtcher on the board | balenaEtcher on the board |
| **Requires a TF boot image** | No | Yes | Yes |
| **Device** | Removable disk on the PC | /dev/mmcblk0 | /dev/nvme0n1 |
| **BOOT1 / BOOT2** | Right / Right | Left / Right | Right / Left |
| **Image** | .img or .img.xz | .img.xz (decompressed during flashing) | .img.xz (decompressed during flashing) |

Summary:

- **TF card**: Connect it to a PC through a card reader and flash the image with Win32 Disk Imager or balenaEtcher.
- **eMMC**: Boot Linux from the flashed TF card. Confirm `/dev/mmcblk0` with `fdisk -l`, copy the image to the board, flash that device with balenaEtcher, and set the switches left/right.
- **NVMe SSD**: Follow the eMMC procedure using `/dev/nvme0n1`. In balenaEtcher, use **Show 1 hidden** if needed. Set the switches right/left. The lab reports stable NVMe operation with Samsung drives.
