---
name: cannjudge-submit
description: Sign in to CANNJudge, download a registry-based operator or npu_kernel_dev kernel project by problem URL, submit editable source, and query evaluation results and rankings. Supports email or phone login with a password, visual CAPTCHA, RSA-encrypted credentials, and session reuse.
---

# Download, Develop, and Submit on CANNJudge

Use `cannjudge_cli.py` or `CANNJudgeClient` from this directory. Both require `requests`. RSA login also requires `pycryptodome`.
Read the problem and its current template from the site before implementing. Follow that template's signature, data types, broadcasting, precision, CANN version, and read-only file restrictions.
Use the current problem specification. Public data in its download package can be used for local validation. Hidden test cases are outside this workflow.

## Choose a Login Method

When a fresh login is required, **ask the user to choose a method before collecting credentials**. Present these choices:

1. Agent chat: the user provides their email address or phone number and password in the session. The agent calls `client.login(account, password)`.
2. Linux or local terminal: the user enters their account and password in their own interactive terminal using `bash /path/to/cannjudge-submit/login.sh`. Password entry is hidden.
3. RSA-encrypted credentials: use the ciphertext and private key path supplied by the user. See [RSA login](references/rsa-login.md).

For example, ask the user to choose between agent chat, hidden entry in a Linux or local terminal, and RSA ciphertext.
An explicit choice or credentials offered by the user count as a selection.
Reuse an existing valid session for downloads and submissions. The CLI loads it automatically. With the SDK, call `client.load_session()`.

### Agent Chat Login

Request credentials after the user selects this method. Explain that chat exposes typed input and the terminal offers hidden entry. Keep the password out of responses, source files, temporary scripts, command-line arguments, logs, and deliverables.
Pass credentials to the SDK at runtime through standard input or variables already in memory. Keep them out of shell commands and omit the full login response from output.
Send credentials only to the official CANNJudge HTTPS login endpoint. If no runtime input channel is available, direct the user to the interactive terminal.

```python
client = CANNJudgeClient()
client.logout()  # Clear the old session on explicit re-login, even if the new login fails.
client.login(account, password)
client.save_session()
```

`account` and `password` are values provided for this login at runtime. Keep real passwords out of the example.
On a login failure, report the error without credentials. Retry or switch methods only with user direction.

### Terminal and CAPTCHA Options

See the [Linux and SSH instructions](references/linux-login.md). By default, login sends a request directly to `/api/users/login` without fetching an image or QR code.

```bash
python3 cannjudge_cli.py login
python3 cannjudge_cli.py login --account "your@email.com"
```

`--email` is a compatibility alias for `--account`. Override automatic detection with `--login-type email|phone`.
The SDK's `login(account, password)` skips CAPTCHA by default. The request sends `account`, `loginType`, and `password`, plus the compatibility field `email` for email login. The response includes `_id`.
Use the optional `--captcha` only when the user selects it or the server explicitly requires it.
The option saves the original SVG in the agent's current working directory (`Path.cwd()`) under a name of the form `cannjudge-captcha-<random>.svg` and retains the file after login.
Use `--captcha-display file` over SSH. In a headless environment, `auto` also saves the file for the user to read.
Use the SDK's optional `captcha_id` and `captcha_code` together. On authentication failure, keep the selected login method and respect the server's verification requirements.
The CLI retains `--password` for compatibility. Prefer hidden terminal entry. The CLI does not read a password from `CANNJUDGE_PASSWORD` automatically.

A saved session contains the user ID, cookies, and login time only.
The default path is `~/.cannjudge/session.json`. Windows uses DPAPI under the current OS account. Linux and macOS use file mode 600.
On the same machine and OS account, sessions can be reused across directories for up to seven days. The server may expire them sooner. Treat cookies as credentials and keep them out of output and submissions.
A Windows DPAPI session is bound to Windows. Sign in under the Linux host account that will submit the project.
A 401 clears the local session. On a 403, check problem and group permissions before resubmitting. `logout` clears the local cache only.
To isolate multiple accounts, put `--session-file PATH` before the subcommand.

## Read and Download a Problem

```bash
python3 cannjudge_cli.py info --problem-url "https://cannjudge.cn/hc_cann_codelabs/cann/add"
python3 cannjudge_cli.py download --problem-url "https://cannjudge.cn/hc_cann_codelabs/cann/add" --output ./add-work
```

`--problem-id ID` is also supported. A full URL resolves the group, contest, and problem in order. Name lookup includes `contestId` to disambiguate problems with the same name.
`info`, `download`, and `submit --dry-run` can access public resources without a local session. Private resources still require server authorization.
The downloader retrieves the ZIP from `/api/problems/{id}/package` and reads `/template` to save metadata in `.cannjudge-project.json`.
It rejects path traversal, symbolic links, and overwrites of existing projects. Use a fresh directory for another download.

## Develop and Submit by Project Type

The default `--project-type auto` selects the workflow from the site's `problem.code_template`.

| Type | Source layout | Submission |
|---|---|---|
| `npu_kernel_dev` | Root-level `kernel.asc` with a direct `run_kernel(...)` entry point | `files: [{path, content}]` |
| Registry-based operator | `code/op_host` and `code/op_kernel`. The project directory may also point directly to `code`. | `tiling_h`, `tiling_key_h`, `host_cpp`, `kernel_cpp` |

For kernel problems, first read the [kernel project guide](references/kernel-project.md). Use `ops-direct-invoke-flash` for kernel design and preserve the downloaded invocation interface and build system.
For registry-based projects, use the existing Ascend C development skill. Implement the data types, shapes, and attributes specified by the problem.

```bash
# Validate the project binding, read-only files, and source list. Print SHA-256 hashes without submitting.
python3 cannjudge_cli.py submit --problem-url "https://cannjudge.cn/hc_cann_codelabs/cann/add" --project-dir ./add-work/project --dry-run
# Submit, record the ID, and query that submission.
python3 cannjudge_cli.py submit --problem-url "https://cannjudge.cn/hc_cann_codelabs/cann/add" --project-dir ./add-work/project --no-wait
python3 cannjudge_cli.py query --submission-id ID
```

When the user has requested submission, submit after implementation and checks. Ask only for missing login or target information.
After a timeout or a missing `submissionId`, check the account's submission records for the problem before retrying. Avoid automatic retries that could create duplicate submissions.
Use the actual compiler or test diagnostics to fix platform failures, then submit the new revision. A `Running` result is still pending.
The default wait is 120 seconds. Use `--max-wait` to adjust it or `--no-wait` to query in stages and keep the user informed.

## Results and Verification

The current success status is `Pass`, with compatibility for the older `Accepted` status. Check every visible test case in the result.
Possible failure statuses include `Fail`, `Wrong Answer`, `Compile Error`, `Runtime Error`, and timeouts. Retain the platform's `msg` to help diagnose failures.
Report `precision_ratio` as provided. Interpret new fields and timing units according to the platform's evaluation documentation.
When local NPU access is unavailable, online evaluation can provide compilation and on-device verification. Report static and CPU checks as such.
Deliver the complete source project, submission ID or accessible link, test results, and limits of the verification. Passing public tests establishes coverage of the cases actually run.

```bash
python3 cannjudge_cli.py rank --problem-id ID
python3 cannjudge_cli.py logout
python3 -m pytest tests -q
```

See the [README](README.md) for SDK, API, and registry-based project usage.
