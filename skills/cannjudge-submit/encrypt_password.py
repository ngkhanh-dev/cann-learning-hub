#!/usr/bin/env python3
"""
RSA Password Encryption Script

Run on a personal PC to encrypt a CANNJudge password with a public key and generate ciphertext.
Provide the ciphertext to the server side (CANNBot), which decrypts it with the private key to log in.

Usage:
    python3 encrypt_password.py

Or specify the public key path:
    python3 encrypt_password.py --public-key /path/to/public.pem

Dependencies:
    pip install pycryptodome
"""

from Crypto.PublicKey import RSA
from Crypto.Cipher import PKCS1_v1_5
import base64
import argparse
import sys
import getpass

DEFAULT_PUBLIC_KEY_PATH = "public.pem"


def encrypt_password(public_key_path: str, password: str) -> str:
    with open(public_key_path, "r", encoding="utf-8") as f:
        public_key_pem = f.read()

    rsa_key = RSA.importKey(public_key_pem)
    cipher = PKCS1_v1_5.new(rsa_key)
    encrypted = base64.b64encode(cipher.encrypt(password.encode())).decode()
    return encrypted


def main():
    parser = argparse.ArgumentParser(description="Encrypt CANNJudge password with RSA")
    parser.add_argument(
        "--public-key",
        default=DEFAULT_PUBLIC_KEY_PATH,
        help=f"Path to public key file (default: {DEFAULT_PUBLIC_KEY_PATH})",
    )
    args = parser.parse_args()

    try:
        with open(args.public_key, "r", encoding="utf-8") as f:
            f.read()
    except FileNotFoundError:
        print(f"Error: Public key file '{args.public_key}' not found")
        print("Please copy public.pem from the server to the current directory or specify its path.")
        sys.exit(1)

    pwd = getpass.getpass("Enter your CANNJudge password: ").strip()
    if not pwd:
        print("Error: Password cannot be empty")
        sys.exit(1)

    encrypted = encrypt_password(args.public_key, pwd)

    print("\n" + "=" * 60)
    print("Encryption complete! Provide the ciphertext below to CANNBot to log in")
    print("=" * 60)
    print(f"\n{encrypted}\n")


if __name__ == "__main__":
    main()
