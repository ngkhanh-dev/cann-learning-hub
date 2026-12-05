#!/usr/bin/env python3
"""
CANNJudge Operator Submission Helper

Provides a command-line interface for the complete CANNJudge operator competition workflow.
"""

import argparse
import requests
import json
import time
import os
import zipfile
import tempfile
import base64
import getpass
import sys
import warnings
import re
import webbrowser
from urllib.parse import quote, urlparse, unquote
from http.cookiejar import Cookie
from pathlib import Path

from session_store import DEFAULT_SESSION_FILE, load_session, save_session
from project_files import extract_package, collect_kernel_files, collect_registry_files

try:
    from Crypto.PublicKey import RSA
    from Crypto.Cipher import PKCS1_v1_5
    HAS_CRYPTO = True
except ImportError:
    HAS_CRYPTO = False


class CANNJudgeError(ValueError):
    """Actionable error message safe for direct display, without credentials or raw server responses."""


def save_captcha_svg(svg: str) -> Path:
    """Preserve the server's SVG verbatim in the agent's current working directory."""
    if not isinstance(svg, str) or not svg.strip():
        raise CANNJudgeError('CAPTCHA image is empty; please request a new one')
    fd, filename = tempfile.mkstemp(prefix='cannjudge-captcha-', suffix='.svg', dir=Path.cwd())
    path = Path(filename)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(svg.encode('utf-8'))
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def decrypt_password(ciphertext_b64: str, private_key_path: str = "private.pem") -> str:
    """Decrypt a password ciphertext using an RSA private key. The returned plaintext password is for internal login API calls only and must never be written to chat, logs, or files."""
    if not HAS_CRYPTO:
        raise ImportError("pycryptodome library is required: pip install pycryptodome")
    with open(private_key_path, "r") as f:
        private_key_pem = f.read()
    rsa_key = RSA.importKey(private_key_pem)
    cipher = PKCS1_v1_5.new(rsa_key)
    ciphertext = base64.b64decode(ciphertext_b64, validate=True)
    sentinel = os.urandom(32)
    plaintext = cipher.decrypt(ciphertext, sentinel=sentinel)
    if plaintext == sentinel:
        raise CANNJudgeError("Ciphertext and private key do not match; please check and try again")
    return plaintext.decode()


class CANNJudgeClient:
    """CANNJudge API Client"""
    
    BASE_URL = "https://cannjudge.cn"
    
    SESSION_MAX_AGE = 7 * 24 * 60 * 60

    def __init__(self, session_file=None):
        self.session = requests.Session()
        self.user_id = None
        self.user_info = None
        self.session_file = Path(session_file or DEFAULT_SESSION_FILE).expanduser()
        self.logged_in_at = None

    def save_session(self):
        """Save only the user ID and cookies; do not store passwords, ciphertexts, or full login responses."""
        self.session.cookies.clear_expired_cookies()
        if not self.user_id or not self.session.cookies:
            raise CANNJudgeError("Login did not return reusable cookies; please check the platform login endpoint")
        cookies = []
        for cookie in self.session.cookies:
            record = vars(cookie).copy()
            record["rest"] = record.pop("_rest")
            cookies.append(record)
        save_session(self.session_file, {
            "version": 1, "base_url": self.BASE_URL,
            "user_id": self.user_id, "logged_in_at": self.logged_in_at,
            "cookies": cookies,
        })

    def load_session(self) -> bool:
        """Restore the local session; the server may still invalidate cookies earlier."""
        try:
            data = load_session(self.session_file)
        except FileNotFoundError:
            return False
        except (OSError, ValueError):
            raise CANNJudgeError("Unable to read login session; please run login again") from None
        try:
            if data["version"] != 1 or data["base_url"] != self.BASE_URL:
                raise ValueError
            user_id = data["user_id"]
            logged_in_at = data["logged_in_at"]
            if not isinstance(user_id, str) or not user_id:
                raise ValueError
            if not 0 <= time.time() - logged_in_at < self.SESSION_MAX_AGE:
                raise ValueError
            cookies = requests.cookies.RequestsCookieJar()
            for record in data["cookies"]:
                cookies.set_cookie(Cookie(**record))
            cookies.clear_expired_cookies()
            if not cookies:
                raise ValueError
        except (KeyError, TypeError, ValueError, AttributeError):
            raise CANNJudgeError("Login session has expired or is corrupted; please run login again") from None
        self.user_id = user_id
        self.user_info = {"_id": user_id}
        self.logged_in_at = logged_in_at
        self.session.cookies = cookies
        return True

    def logout(self):
        """Clear the local session; this does not guarantee revoking sessions on the server or other devices."""
        try:
            self.session_file.unlink()
        except FileNotFoundError:
            pass
        self.session.cookies.clear()
        self.user_id = self.user_info = self.logged_in_at = None

    def login_interactive(self, email: str, *, captcha=False, login_type=None,
                          captcha_display='auto') -> dict:
        """Prompt the user for a password in a real terminal; never fall back to echoed input."""
        if not sys.stdin.isatty():
            raise CANNJudgeError("Please run login in your own interactive terminal; for agent chat login, call login(account, password)")
        if captcha_display not in ('auto', 'file', 'browser'):
            raise CANNJudgeError('CAPTCHA display mode must be auto, file, or browser')
        captcha_id = captcha_code = None
        if captcha:
            challenge = self.get_captcha()
            captcha_id = challenge['captchaId']
            image_path = save_captcha_svg(challenge['image'])
            print(f'CAPTCHA SVG (agent current working directory): {image_path}')
            remote = bool(os.environ.get('SSH_CONNECTION') or os.environ.get('SSH_TTY'))
            headless_linux = sys.platform.startswith('linux') and not (
                os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
            open_browser = captcha_display == 'browser' or (
                captcha_display == 'auto' and not remote and not headless_linux)
            opened = False
            if open_browser:
                try:
                    opened = webbrowser.open(image_path.as_uri())
                except (webbrowser.Error, OSError):
                    pass
            if not opened:
                print('Please keep this terminal waiting, view the SVG above directly, or download it to your computer via SFTP/SCP.')
            print('The original SVG from the server is preserved in the current working directory without format conversion.')
            captcha_code = input('Enter the CAPTCHA code from the image: ').strip()
            if not captcha_code:
                raise CANNJudgeError('CAPTCHA code cannot be empty')
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                password = getpass.getpass("Enter CANNJudge password (input hidden): ")
            except (getpass.GetPassWarning, EOFError):
                raise CANNJudgeError("Current terminal does not support secure password input; please use a local terminal or RSA ciphertext login") from None
        if not password:
            raise CANNJudgeError("Password cannot be empty")
        try:
            return self.login(email, password, login_type=login_type,
                              captcha_id=captcha_id, captcha_code=captcha_code)
        finally:
            del password  # Release reference; Python does not guarantee immediate memory erasure of strings.

    def _check_response(self, resp):
        if resp.status_code == 401:
            self.logout()
            raise CANNJudgeError("Login session has expired; please run login again. This operation was not retried automatically")
        resp.raise_for_status()
    
    def get_captcha(self) -> dict:
        resp = self.session.get(f'{self.BASE_URL}/api/users/captcha', timeout=30)
        resp.raise_for_status()
        result = resp.json()
        if not result.get('captchaId') or not isinstance(result.get('image'), str):
            raise CANNJudgeError('Platform did not return a valid CAPTCHA')
        return result

    def login(self, email: str, password: str, *, login_type=None,
              captcha_id=None, captcha_code=None) -> dict:
        """Log in to CANNJudge (password is plaintext)."""
        self.session.cookies.clear()
        self.user_id = self.user_info = self.logged_in_at = None
        account_type = login_type or ('phone' if re.fullmatch(r'\d{6,15}', email) else 'email')
        payload = {'account': email, 'loginType': account_type, 'password': password}
        if account_type == 'email':
            payload['email'] = email  # compatibility with older deployments
        if bool(captcha_id) != bool(captcha_code):
            raise CANNJudgeError('captchaId and captchaCode must be provided together')
        if captcha_id:
            payload.update(captchaId=captcha_id, captchaCode=captcha_code)
        resp = self.session.post(
            f"{self.BASE_URL}/api/users/login",
            json=payload,
            timeout=30
        )
        resp.raise_for_status()
        
        user_info = resp.json()
        if not isinstance(user_info, dict) or not isinstance(user_info.get("_id"), str) or not user_info["_id"]:
            raise CANNJudgeError("Login response is missing user ID; please check your account or the platform API")
        self.user_info = user_info
        self.user_id = user_info["_id"]
        self.logged_in_at = time.time()
        
        return self.user_info
    
    def login_with_ciphertext(self, email: str, ciphertext: str,
                              private_key_path: str = "private.pem", **login_options) -> dict:
        """Log in to CANNJudge (ciphertext is the RSA-encrypted password, decrypted on the server with the private key).
        The decrypted plaintext password is for internal login API calls only and must never be written to chat, logs, or files."""
        password = decrypt_password(ciphertext, private_key_path)
        try:
            return self.login(email, password, **login_options)
        finally:
            del password
    
    def get_problem(self, problem_id: str) -> dict:
        """Fetch problem information."""
        resp = self.session.get(
            f"{self.BASE_URL}/api/problems/{problem_id}",
            timeout=30
        )
        self._check_response(resp)
        return resp.json()

    def _get_json(self, path, params=None):
        resp = self.session.get(self.BASE_URL + path, params=params, timeout=30)
        self._check_response(resp)
        return resp.json()

    def resolve_problem(self, value: str) -> dict:
        """Resolve the full group/contest/problem URL without confusing names across contests."""
        if not value.startswith(('http://', 'https://')):
            return self.get_problem(value)
        parsed = urlparse(value)
        if parsed.scheme != 'https' or parsed.netloc != 'cannjudge.cn':
            raise CANNJudgeError('Problem URL must be from https://cannjudge.cn')
        parts = [unquote(p) for p in (parsed.fragment.split('?')[0] if parsed.fragment.startswith('/') else parsed.path).strip('/').split('/')]
        if len(parts) < 3:
            raise CANNJudgeError('Please provide the full problem URL containing group, contest, and problem names')
        group_name, contest_name, problem_name = parts[:3]
        if group_name == 'public':
            group = self._get_json('/api/groups/public')
        else:
            group = self._get_json('/api/groups/name/' + quote(group_name, safe=''))
        contests = self._get_json('/api/contests/group/' + group['_id'])
        matches = [c for c in contests if c.get('name') == contest_name or c.get('_id') == contest_name]
        if len(matches) != 1:
            raise CANNJudgeError('Unable to uniquely locate the contest in the specified group')
        contest_id = matches[0]['_id']
        params = {'contestId': contest_id}
        if self.user_id:
            params['userId'] = self.user_id
        problem = self._get_json('/api/problems/name/' + quote(problem_name, safe=''), params)
        if problem.get('contest_id') != contest_id:
            raise CANNJudgeError('Contest returned for the problem does not match the URL')
        return problem

    def get_template(self, problem_id):
        return self._get_json(f'/api/problems/{problem_id}/template',
                              {'userId': self.user_id} if self.user_id else None)
    
    def download_package(self, problem_id: str, output_dir: str = None, *,
                         include_metadata=False) -> str:
        """Download the project template."""
        resp = self.session.get(
            f"{self.BASE_URL}/api/problems/{problem_id}/package",
            params={"userId": self.user_id},
            timeout=60
        )
        self._check_response(resp)
        
        if output_dir is None:
            output_dir = tempfile.mkdtemp()
        problem = self.get_problem(problem_id) if include_metadata else None
        template = self.get_template(problem_id) if include_metadata else None
        return extract_package(resp.content, output_dir, problem, template)

    def prepare_submission(self, problem_id, project_dir, project_type='auto'):
        if project_type == 'auto':
            problem = self.get_problem(problem_id)
            project_type = problem.get('code_template') or 'registry'
        if project_type == 'npu_kernel_dev':
            files = collect_kernel_files(project_dir, self.get_template(problem_id), problem_id)
            return {'problemId': problem_id, 'userId': self.user_id, 'files': files}
        return {'problemId': problem_id, 'userId': self.user_id,
                **collect_registry_files(project_dir)}

    def submit_payload(self, payload):
        if not self.user_id or payload.get('userId') != self.user_id:
            raise CANNJudgeError('Please log in first and ensure the submission account matches')
        resp = self.session.post(f'{self.BASE_URL}/api/submissions/submit', json=payload, timeout=30)
        self._check_response(resp)
        result = resp.json()
        submission_id = result.get('data', {}).get('submissionId')
        if not submission_id:
            raise CANNJudgeError('Submission response is missing submissionId; please check submission history before retrying to avoid duplicate submissions')
        return submission_id
    
    def submit(self, problem_id: str, 
               tiling_h: str, tiling_key_h: str,
               host_cpp: str, kernel_cpp: str) -> str:
        """Submit code."""
        payload = {
            "problemId": problem_id,
            "userId": self.user_id,
            "tiling_h": tiling_h,
            "tiling_key_h": tiling_key_h,
            "host_cpp": host_cpp,
            "kernel_cpp": kernel_cpp
        }
        
        return self.submit_payload(payload)
    
    def get_submission(self, submission_id: str) -> dict:
        """Query submission result."""
        resp = self.session.get(
            f"{self.BASE_URL}/api/submissions/{submission_id}",
            timeout=30
        )
        self._check_response(resp)
        return resp.json()
    
    def wait_for_result(self, submission_id: str, 
                        max_wait: int = 120, interval: int = 3) -> dict:
        """Wait for submission evaluation to finish and return the result."""
        if max_wait < 0 or interval <= 0:
            raise CANNJudgeError('max_wait cannot be negative and polling interval must be greater than 0')
        deadline = time.monotonic() + max_wait
        while True:
            result = self.get_submission(submission_id)
            status = result.get("status")
            if status in ["Pass", "Fail", "Accepted", "Wrong Answer",
                          "Compile Error", "Runtime Error",
                          "Time Limit Exceeded", "Memory Limit Exceeded", "System Error"]:
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return result
            time.sleep(min(interval, remaining))
    
    def get_rankings(self, problem_id: str) -> list:
        """Fetch leaderboard rankings."""
        resp = self.session.get(
            f"{self.BASE_URL}/api/submissions/problem/{problem_id}/latest",
            timeout=30
        )
        self._check_response(resp)
        return resp.json()


def print_submission_result(result: dict):
    """Print submission result."""
    status = result.get("status", "Unknown")
    print(f"\n{'='*60}")
    print(f"Status: {status}")
    print(f"{'='*60}")
    
    if result.get('msg'):
        print(result['msg'])
    if "result" in result:
        print("\nTest case results:")
        for idx, tc in enumerate(result["result"]):
            tc_status = tc.get("testcase_status", "Unknown")
            precision = tc.get("precision_ratio", "N/A")
            elapsed = tc.get("time", "N/A")
            print(f"  Case {idx+1}: {tc_status}")
            print(f"           precision_ratio: {precision}, time (raw platform value): {elapsed}")
            if tc.get('msg'):
                print(f"           {tc['msg']}")
        passed = sum(tc.get('testcase_status') in ('Pass', 'Accepted') for tc in result['result'])
        print(f"Passed: {passed}/{len(result['result'])}")


def main():
    parser = argparse.ArgumentParser(
        description="CANNJudge Operator Submission Helper"
    )
    parser.add_argument("--session-file", help="Path to session file (default: ~/.cannjudge/session.json)")
    
    subparsers = parser.add_subparsers(dest="command", help="Command")
    def problem_selector(subparser):
        group = subparser.add_mutually_exclusive_group(required=True)
        group.add_argument('--problem-id', help='Problem ID')
        group.add_argument('--problem-url', help='Full URL containing group/contest/problem names')

    info_parser = subparsers.add_parser('info', help='Read problem description and project type from the website')
    problem_selector(info_parser)
    
    # Login command
    login_parser = subparsers.add_parser("login", help="Log in to CANNJudge")
    login_parser.add_argument("--account", "--email", dest="email", help="Email or phone number; prompted in terminal if omitted")
    login_parser.add_argument("--login-type", choices=['email', 'phone'], help="Inferred from account format by default")
    login_parser.add_argument("--captcha", action="store_true", help="Fetch CAPTCHA image and prompt user in terminal (optional; use only when explicitly required by the platform)")
    login_parser.add_argument('--captcha-display', choices=['auto', 'file', 'browser'], default='auto',
                              help='CAPTCHA display mode: auto saves file only on SSH/headless Linux; file never opens browser')
    login_parser.add_argument("--captcha-id", help="Existing CAPTCHA ID, used with --captcha-code")
    login_parser.add_argument("--captcha-code", help="CAPTCHA code read by the user, used with --captcha-id")
    credentials = login_parser.add_mutually_exclusive_group()
    credentials.add_argument("--password", help="Legacy compatibility; omitting this flag to use hidden terminal input is recommended")
    credentials.add_argument("--ciphertext", help="RSA-encrypted password ciphertext (compatibility mode)")
    login_parser.add_argument("--private-key", default="private.pem", help="Path to RSA private key")
    subparsers.add_parser("logout", help="Clear locally saved login session")
    
    # Download command
    download_parser = subparsers.add_parser("download", help="Download project template")
    problem_selector(download_parser)
    download_parser.add_argument("--output", help="Output directory")
    
    # Submit command
    submit_parser = subparsers.add_parser("submit", help="Submit code")
    problem_selector(submit_parser)
    submit_parser.add_argument("--project-dir", required=True, help="Project directory")
    submit_parser.add_argument('--project-type', choices=['auto', 'npu_kernel_dev', 'registry'], default='auto', help='Auto-detected from the website code_template by default')
    submit_parser.add_argument('--dry-run', action='store_true', help='Verify against template and display files to submit without creating a submission')
    submit_parser.add_argument('--no-wait', action='store_true', help='Return immediately after obtaining the submission ID')
    submit_parser.add_argument('--max-wait', type=int, default=120, help='Maximum seconds to wait for result')
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Query submission result")
    query_parser.add_argument("--submission-id", required=True, help="Submission ID")
    
    # Leaderboard command
    rank_parser = subparsers.add_parser("rank", help="View leaderboard")
    rank_parser.add_argument("--problem-id", required=True, help="Problem ID")
    
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0
    try:
        return run_command(args)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        if args.command == 'login' and status in (400, 401):
            print('Error: Login failed; please check your account and password. Use --captcha only when explicitly required by the platform', file=sys.stderr)
        elif status == 401:
            print("Error: Login failed; please check your email and password", file=sys.stderr)
        elif status == 403:
            print("Error: Access denied by the platform; please check account permissions or log in again", file=sys.stderr)
        else:
            print(f"Error: Platform request failed (HTTP {status})", file=sys.stderr)
    except requests.RequestException:
        print("Error: Unable to connect to CANNJudge; please check your network and try again", file=sys.stderr)
    except CANNJudgeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
    except (ValueError, OSError, ImportError) as exc:
        # Do not print response bodies or tracebacks to avoid exposing login request contents.
        if args.command == "login":
            print("Error: Failed to log in or save session; please check terminal, credentials, key, and session file permissions", file=sys.stderr)
        else:
            print(f"Error: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\nOperation cancelled", file=sys.stderr)
    return 1


def run_command(args):
    
    # Create client
    client = CANNJudgeClient(session_file=args.session_file)
    if args.command == "logout":
        client.logout()
        print("Local login session cleared")
        return 0
    
    if args.command == "login":
        if not args.email:
            if not sys.stdin.isatty():
                raise CANNJudgeError('Please run login in your own interactive terminal')
            args.email = input('CANNJudge account (email or phone number): ').strip()
        if not args.email:
            raise CANNJudgeError('Account cannot be empty')
        # Clear previous session so failed account switches or re-logins do not silently reuse the old account.
        client.logout()
        if args.ciphertext:
            if args.captcha:
                raise CANNJudgeError('Use --captcha-id and --captcha-code with RSA login; use --captcha with standard account/password login')
            result = client.login_with_ciphertext(args.email, args.ciphertext, args.private_key,
                                                 login_type=args.login_type,
                                                 captcha_id=args.captcha_id, captcha_code=args.captcha_code)
        elif args.password:
            print("Tip: Omit --password to enter it hidden in the terminal and avoid saving it in command history", file=sys.stderr)
            result = client.login(args.email, args.password, login_type=args.login_type,
                                  captcha_id=args.captcha_id, captcha_code=args.captcha_code)
        else:
            if args.captcha_id or args.captcha_code:
                raise CANNJudgeError('Use --captcha to automatically fetch a CAPTCHA when using hidden password login')
            result = client.login_interactive(args.email, captcha=args.captcha, login_type=args.login_type,
                                              captcha_display=args.captcha_display)
        client.save_session()
        print(f"Login successful!")
        print(f"User ID: {result['_id']}")
        print("Login session saved and will be reused automatically by subsequent commands; simply log in again once it expires")
        return 0

    loaded = client.load_session()
    if not loaded and args.command not in ('info', 'download') and not (args.command == 'submit' and args.dry_run):
        print("Error: Please run login in your own terminal first", file=sys.stderr)
        return 1
        
    if args.command in ('info', 'download', 'submit'):
        if args.problem_url:
            args.problem_id = client.resolve_problem(args.problem_url)['_id']

    if args.command == 'info':
        print(json.dumps(client.get_problem(args.problem_id), ensure_ascii=False, indent=2))
        return 0

    if args.command == "download":
        
        print(f"Downloading project template for problem {args.problem_id}...")
        extract_dir = client.download_package(args.problem_id, args.output, include_metadata=True)
        print(f"Project extracted to: {extract_dir}")
        
    elif args.command == "submit":
        payload = client.prepare_submission(args.problem_id, args.project_dir, args.project_type)
        if args.dry_run:
            files = payload.get('files') or [{'path': k, 'content': v} for k, v in payload.items() if k not in ('problemId', 'userId')]
            import hashlib
            print(json.dumps({'problemId': args.problem_id, 'files': [
                {'path': f['path'], 'bytes': len(f['content'].encode('utf-8')),
                 'sha256': hashlib.sha256(f['content'].encode('utf-8')).hexdigest()} for f in files
            ]}, ensure_ascii=False, indent=2))
            return 0
        
        print(f"Submitting code to problem {args.problem_id}...")
        submission_id = client.submit_payload(payload)
        print(f"Submission successful! Submission ID: {submission_id}")
        
        if not args.no_wait:
            print("\nWaiting for result...")
            result = client.wait_for_result(submission_id, max_wait=args.max_wait)
            print_submission_result(result)
        
    elif args.command == "query":
        if not client.user_id:
            print("Error: Please log in first")
            return 1
        
        result = client.get_submission(args.submission_id)
        print_submission_result(result)
        
    elif args.command == "rank":
        if not client.user_id:
            print("Error: Please log in first")
            return 1
        
        rankings = client.get_rankings(args.problem_id)
        
        print(f"\nLeaderboard for problem {args.problem_id}:")
        print("=" * 60)
        
        # Sort by status and score
        sorted_rankings = sorted(
            rankings,
            key=lambda x: (x.get("status") in ('Pass', 'Accepted'), x.get("score", 0)),
            reverse=True
        )
        
        for i, item in enumerate(sorted_rankings[:20]):
            user_id = item.get("user_id", "unknown")
            status = item.get("status", "unknown")
            score = item.get("score", "N/A")
            print(f"{i+1:3d}. {user_id:24s} | {status:15s} | score: {score}")
    
    if loaded:
        try:
            client.save_session()
        except (OSError, ValueError):
            print("Note: The operation completed, but the local session could not be updated; you may need to log in again before the next use", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
