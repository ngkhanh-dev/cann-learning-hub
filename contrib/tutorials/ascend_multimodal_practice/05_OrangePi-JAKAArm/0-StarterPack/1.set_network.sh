#!/bin/bash

# 1. Connect to wireless network (Student Innovation Center Wi-Fi)
# nmcli dev wifi connect "sic-guest" password ""
sudo nmcli connection modify "sic-guest" ipv4.route-metric 50
sudo nmcli connection down "sic-guest" && sudo nmcli connection up "sic-guest"

# 2. Modify lightdm.conf
LIGHTDM_CONF="/etc/lightdm/lightdm.conf"
AUTOLOGIN_LINE="autologin-user=HwHiAiUser"

if [ -f "$LIGHTDM_CONF" ]; then
    # Check whether the setting already exists
    if ! grep -q "^$AUTOLOGIN_LINE" "$LIGHTDM_CONF"; then
        echo "Adding auto-login configuration to $LIGHTDM_CONF..."
        echo -e "\n$AUTOLOGIN_LINE" | sudo tee -a "$LIGHTDM_CONF" > /dev/null
    else
        echo "Auto-login configuration already exists in $LIGHTDM_CONF"
    fi
else
    echo "Warning: $LIGHTDM_CONF does not exist!"
fi

# 3. Modify sleep.conf
SLEEP_CONF="/etc/systemd/sleep.conf"
TEMP_FILE=$(mktemp)

if [ -f "$SLEEP_CONF" ]; then
    echo "Updating sleep settings in $SLEEP_CONF..."
    
    # Process file contents
    while IFS= read -r line; do
        case "$line" in
            "#AllowSuspend=yes")
                echo "AllowSuspend=no" >> "$TEMP_FILE"
                ;;
            "#AllowHibernation=yes")
                echo "AllowHibernation=no" >> "$TEMP_FILE"
                ;;
            "#AllowSuspendThenHibernate=yes")
                echo "AllowSuspendThenHibernate=no" >> "$TEMP_FILE"
                ;;
            *)
                echo "$line" >> "$TEMP_FILE"
                ;;
        esac
    done < "$SLEEP_CONF"
    
    # Replace original file
    sudo mv "$TEMP_FILE" "$SLEEP_CONF"
    sudo chmod 644 "$SLEEP_CONF"
else
    echo "Warning: $SLEEP_CONF does not exist!"
    rm -f "$TEMP_FILE"
fi

# 4. Add Git mirror acceleration
echo -e '\n[url "https://githubfast.com/"]\n  insteadOf = https://github.com/' >> ~/.gitconfig

# 5. Install pygame
pip install pygame playsound -i https://pypi.tuna.tsinghua.edu.cn/simple
