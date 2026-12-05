#!/bin/bash

# Color definitions
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${YELLOW}=== Network Configuration Script ===${NC}"

# Set variables
CONNECTION_NAME="Wired Connection 1"
INTERFACE="eth0"
IP_ADDRESS="10.100.196.200/24"
GATEWAY="10.100.196.254"
DNS="10.96.0.100"

echo "Configuration details:"
echo "Interface: $INTERFACE"
echo "IP Address: $IP_ADDRESS"
echo "Gateway: $GATEWAY"
echo "DNS: $DNS"
echo

# Check if NetworkManager is running
if ! systemctl is-active --quiet NetworkManager; then
    echo -e "${RED}NetworkManager is not running, starting it...${NC}"
    sudo systemctl start NetworkManager
fi

# Delete existing connection (if present)
if nmcli con show | grep -q "$CONNECTION_NAME"; then
    echo "Deleting existing connection: $CONNECTION_NAME"
    sudo nmcli con delete "$CONNECTION_NAME"
fi

# Create new connection
echo "Creating new connection..."
sudo nmcli con add type ethernet con-name "$CONNECTION_NAME" ifname $INTERFACE \
    ipv4.addresses $IP_ADDRESS \
    ipv4.gateway $GATEWAY \
    ipv4.dns $DNS \
    ipv4.method manual

# Activate connection
echo "Activating connection..."
sudo nmcli con up "$CONNECTION_NAME"

# Verify configuration
echo -e "\n${GREEN}Verifying network configuration:${NC}"
ip addr show $INTERFACE
echo
echo -e "${GREEN}Routing table:${NC}"
ip route
echo
echo -e "${GREEN}DNS configuration:${NC}"
cat /etc/resolv.conf

echo -e "\n${GREEN}Network configuration complete!${NC}"