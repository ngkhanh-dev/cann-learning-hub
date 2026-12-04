# Orange Pi Starter Pack

This setup enables the Orange Pi to announce its IP address after boot. **Instructors and teaching assistants** should perform the setup.

### Setup

Connect the Orange Pi to an external HDMI display and attach a USB sound card and speaker.

1. Select the Wi-Fi icon at the top right of the desktop and connect to the lab network (SSID: sic-guest).

2. Run `git clone https://gitee.com/myronx/OrangePi-SIC`.

3. Use `pwd` to confirm the project path is `/home/HwHiAiUser/OrangePi-SIC/00-StarterPack`.

    ```bash
    # Configure Wi-Fi and automatic login, and disable sleep
    bash 1.set_network.sh

    # Configure the service to start at boot
    bash 2.install_services.sh
    ```

4. Run `sudo reboot` after setup.

5. Check that the board announces its IP address at boot. If it does, write the address on a label and attach it to the enclosure for later use.

Keep the project in its configured location after setup.