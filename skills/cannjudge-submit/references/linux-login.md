# Linux and SSH Terminal Login

Sign in on the Linux host and under the OS account that will download and submit projects.
For a fresh login, choose agent chat, hidden terminal entry, or RSA. This guide covers the terminal method. It calls the login endpoint directly by default and requires no image or QR code.

## Sign In from the Agent's Working Directory

Keep the current directory set to the agent's project workspace and invoke the skill by absolute path.
Install dependencies in the current Python environment, then run the following command with your own path and account:

```bash
python3 -m pip install requests
bash /path/to/cannjudge-submit/login.sh --account 'your@email.com'
```

You can also run the CLI directly:

```bash
python3 /path/to/cannjudge-submit/cannjudge_cli.py login --account 'your@email.com'
```

If your system Python blocks package installation, create and activate a virtual environment in your working directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install requests
```

Omit `--account` to enter an email address or phone number at the terminal prompt.
For a custom session path, use the CLI directly and place `--session-file PATH` before the `login` subcommand.
The `login.sh` script preserves the caller's working directory.

## Optional SVG CAPTCHA

Add `--captcha --captcha-display file` only when the user selects CAPTCHA or the platform explicitly requires it.

1. The CLI saves the SVG returned by the server **as received**, without rasterization or format conversion.
2. It prints the full path to a file in the **agent's current working directory**, such as `/work/my-agent/cannjudge-captcha-<random>.svg`, and waits for input.
3. Open the SVG in the workspace. If the remote workspace cannot display it, copy it to your computer with SFTP or SCP.
4. Return to the Linux terminal, enter the CAPTCHA, and enter the password at the hidden prompt.

Replace the username, host, and SVG path with the values for your session:

```bash
scp 'user@server:/work/my-agent/cannjudge-captcha-actual-random-value.svg' ./cannjudge-captcha.svg
```

On Linux the SVG uses file mode 600. Each request uses a new filename to avoid overwrites. The file is retained after success, failure, or cancellation and can be deleted manually.
The current directory is the directory where the command runs (`pwd` or `Path.cwd()`).
If the CAPTCHA expires, rerun the command for a fresh image. Keep session files private when sharing the SVG.

`--captcha-display auto` uses file mode over SSH or on Linux without `DISPLAY` or `WAYLAND_DISPLAY`. The `file` option never opens a browser, and `browser` is intended for machines with a desktop. All three modes save the SVG under the same naming rule.
An interactive TTY is required. Enter the password at the hidden prompt.

## Reuse the Session

A successful login saves the session on the Linux host under `~/.cannjudge/session.json` with file mode 600. The same OS account reuses it automatically.
The working-directory rule applies only to CAPTCHA images. Windows DPAPI sessions are tied to Windows and require a fresh login on Linux.
Keep the same account between login and submission, including when using `sudo`.
