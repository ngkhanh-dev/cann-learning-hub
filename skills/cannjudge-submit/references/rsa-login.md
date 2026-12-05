# RSA Ciphertext Login (Compatibility Mode)

Use this method when the user needs to provide a password to the execution environment as ciphertext and cannot use an interactive terminal. In ordinary use, first try the saved session or have the user run `login --email EMAIL` in their own terminal.

RSA ciphertext login uses the existing format and requires `pip install pycryptodome`.

1. In the execution environment, run `python3 generate_key.py` to create `private.pem` and `public.pem`.
2. Keep the private key in the execution environment. Download only the public key and `encrypt_password.py` to the user's computer.
3. On the user's computer, run `python3 encrypt_password.py --public-key public.pem` and enter the password at the hidden prompt.
4. Log in using the generated ciphertext:

```bash
python3 cannjudge_cli.py login --email "your@email.com" --ciphertext "RSA_CIPHERTEXT" --private-key private.pem
```

A successful login saves a session. Subsequent downloads, submissions, result queries, and ranking requests reuse it. Once the session expires, the same ciphertext can be reused if both the password and key are unchanged.

Keep plaintext passwords out of chat, command-line arguments, environment variables, and files. Keep private keys and session files out of the repository. Store ciphertext as a sensitive credential.

If the private key is lost, use hidden terminal entry or generate a new key pair in the execution environment and encrypt the password again. Old ciphertext requires the original private key.
