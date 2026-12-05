# CANNJudge Operator Submission Skill

This skill supports password login by email address or phone number, optional visual CAPTCHA, and session reuse. It can download registry-based operator projects and `npu_kernel_dev` kernel projects, submit their source, and query evaluation results.

## Quick Start

For a fresh login, the agent first asks the user to choose **agent chat, hidden entry in a Linux or local terminal, or RSA ciphertext**. A valid session is reused automatically.

If the user selects chat, the agent calls `client.login(account, password)` with runtime values and then calls `client.save_session()`. It keeps the password out of replies, scripts, and logs. Terminal login offers hidden password entry.

**Linux or SSH terminal** users can run `bash /path/to/cannjudge-submit/login.sh` and enter the account and password at the terminal. The password is hidden. The default login request requires no image or QR code.

```bash
python3 -m pip install requests
python3 cannjudge_cli.py login
python3 cannjudge_cli.py login --account "your@email.com" --login-type email
```

`--email` is a compatibility alias for `--account`. Add `--captcha` when explicitly required. The original SVG is saved to the agent's current working directory.
See the [Linux login instructions](references/linux-login.md). Use a fresh Linux login when moving from a Windows session.
The default session file is `~/.cannjudge/session.json`. Windows uses DPAPI encryption. POSIX systems use file mode 600. The file stores only the user ID, cookies, and login time.

The CLI neither saves passwords nor logs in automatically from a password environment variable. `logout` clears the local session. To isolate accounts, put `--session-file PATH` before the subcommand.

## Download, Develop, and Submit

```bash
python3 cannjudge_cli.py info --problem-url "https://cannjudge.cn/hc_cann_codelabs/cann/add"
python3 cannjudge_cli.py download --problem-url "https://cannjudge.cn/hc_cann_codelabs/cann/add" --output ./add-work
# Validate the editable source first.
python3 cannjudge_cli.py submit --problem-url "https://cannjudge.cn/hc_cann_codelabs/cann/add" --project-dir ./add-work/project --dry-run
# Submit the authorized project and query the resulting ID.
python3 cannjudge_cli.py submit --problem-url "https://cannjudge.cn/hc_cann_codelabs/cann/add" --project-dir ./add-work/project --no-wait
python3 cannjudge_cli.py query --submission-id ID
python3 cannjudge_cli.py rank --problem-id ID
```

Problem selectors also support `--problem-id ID`. Full URLs preserve the group and contest scope to disambiguate problems with the same name.
The default `--project-type auto` follows the site's `code_template`. You can explicitly select `npu_kernel_dev` or `registry`.
The downloader retains the complete ZIP and project files, creates a credential-free template manifest, and protects existing projects from overwrites.

- Kernel projects submit editable files from the online template and any valid root-level `.asc` or `.h` files in the `files` array.
- Registry-based projects use the original four fields. Source files are read from `op_kernel/*_tiling.h`, optional `tiling_key_*.h`, `op_host/*.cpp`, and `op_kernel/*.cpp`. Ambiguous matches stop the submission.
- `--dry-run` prints file sizes and SHA-256 hashes without submitting source.
- Modified read-only files, missing source, a mismatched problem binding, and paths outside the project all stop the operation.

See [kernel-project.md](references/kernel-project.md) for the kernel interface and its constraints.

## SDK

```python
from cannjudge_cli import CANNJudgeClient, print_submission_result

client = CANNJudgeClient()
if not client.load_session():
    raise RuntimeError("Run cannjudge_cli.py login in your own terminal first")
problem = client.resolve_problem("https://cannjudge.cn/hc_cann_codelabs/cann/add")
folder = client.download_package(problem['_id'], './fresh-output', include_metadata=True)
# Finish editing the editable source in folder before continuing.
payload = client.prepare_submission(problem['_id'], folder)
submission_id = client.submit_payload(payload)
print_submission_result(client.wait_for_result(submission_id))
client.save_session()
```

The SDK retains `submit(problem_id, tiling_h, tiling_key_h, host_cpp, kernel_cpp)` for compatibility.
Use `login_interactive(account)` from the user's own interactive terminal, then call `save_session()` explicitly.
Existing integrations can call `login(account, password)`. Keep the password and full response out of output.

## API

| Operation | Endpoint |
|---|---|
| CAPTCHA | `GET /api/users/captcha` returns `captchaId` and `image`. Save the original SVG as received. |
| Login | `POST /api/users/login` accepts `account`, `loginType`, and `password`, with optional paired fields `captchaId` and `captchaCode`. |
| Problem | `GET /api/problems/{id}` |
| Lookup by name | `GET /api/problems/name/{name}?contestId=...` |
| Template manifest | `GET /api/problems/{id}/template?userId=...` |
| Download ZIP | `GET /api/problems/{id}/package?userId=...` |
| Submit | `POST /api/submissions/submit` accepts `problemId`, `userId`, and `files`, or the original four source fields. |
| Submission status | `GET /api/submissions/{id}` |
| Latest rankings | `GET /api/submissions/problem/{id}/latest` |

A successful submission response includes `data.submissionId`. The success state is `Pass`, with compatibility for `Accepted`. Read each case's `testcase_status`, `precision_ratio`, `time`, and `msg`.
Report the platform's timing values as returned. The default wait is 120 seconds. Adjust it with `--max-wait`, or use the submission ID to query after `--no-wait`.
After a timeout or missing submission ID, check existing submissions before another POST. A 401 clears the session. On a 403, check problem and group permissions first.

## RSA Compatibility Mode

See [rsa-login.md](references/rsa-login.md). `login_with_ciphertext` accepts the same login keyword arguments as `login`.
Use `--captcha-id` and `--captcha-code` when the user already has and reads a CAPTCHA. Ordinary password login skips CAPTCHA by default.
`--password` is retained for compatibility and warns about exposure through command history. Use hidden terminal entry where possible.

## Verification

```bash
python3 -m pytest tests -q
```

The tests cover hidden password entry, session persistence and expiry, email and phone CAPTCHA requests, registry-project compatibility, multi-file kernel submissions, read-only protection, path safety, problem scoping, and the `Pass` terminal state.
The Add kernel project passed the platform's end-to-end evaluation on 2026-09-10. Submission `6aa27abe2d3dd2c5ae243b01` returned `Pass` for 15 of 15 test cases.
