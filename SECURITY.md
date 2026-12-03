# Security Statement

## Recommended Execution User

For security reasons, it is not recommended to run any commands using `root` or other administrative accounts. Follow the principle of least privilege.

## File Permission Control

- Users are advised to set the system `umask` to `0027` or stricter on both hosts (including host machines) and containers, ensuring that newly created directories have a maximum default permission of `750` and newly created files have a maximum default permission of `640`.
- Users are advised to enforce proper access controls and security measures for sensitive assets, including personal private data, commercial assets, source files, and files saved during development. For example, when configuring permissions for this project's installation directory or public input data files, refer to [Appendix A: Recommended Maximum Permissions for Files and Directories](#appendix-a-recommended-maximum-permissions-for-files-and-directories).
- Users must properly manage permissions during installation and operation; refer to [Appendix A: Recommended Maximum Permissions for Files and Directories](#appendix-a-recommended-maximum-permissions-for-files-and-directories) for recommended file permission settings.

## Build Security Statement

When compiling and installing this project from source, intermediate files are generated during the build process. After compilation completes, you are advised to apply appropriate permission controls to these intermediate files to ensure file security.

## Runtime Security Statement

- If an exception occurs during runtime, the process will exit and print error messages. Refer to the error output to diagnose the root cause.

## Public Network Address Disclosure
The public network addresses included in this project's codebase are listed below:

| Type | Open-Source Code URL | File Name | Public IP / Public URL / Domain / Email / Archive URL | Purpose |
| :---: | :---: | :--- | :--- | :--- |
| Dependency | N/A | cmake/third_party/gtest.cmake | [googletest-1.14.0.tar.gz](https://gitcode.com/cann-src-third-party/googletest/releases/download/v1.14.0/googletest-1.14.0.tar.gz) | Downloads googletest source code from GitCode as a build dependency |

---

## Vulnerability Reporting Mechanism
[Vulnerability Management](https://gitcode.com/cann/community/blob/master/security/security.md)

## Appendix

### Appendix A: Recommended Maximum Permissions for Files and Directories

| Category | Recommended Maximum Linux Permissions |
| --- | --- |
| User home directory | 750 (`rwxr-x---`) |
| Program files (including scripts, libraries, etc.) | 550 (`r-xr-x---`) |
| Program file directory | 550 (`r-xr-x---`) |
| Configuration files | 640 (`rw-r-----`) |
| Configuration file directory | 750 (`rwxr-x---`) |
| Log files (completed or archived) | 440 (`r--r-----`) |
| Log files (actively being written) | 640 (`rw-r-----`) |
| Log file directory | 750 (`rwxr-x---`) |
| Debug files | 640 (`rw-r-----`) |
| Debug file directory | 750 (`rwxr-x---`) |
| Temporary file directory | 750 (`rwxr-x---`) |
| Maintenance and upgrade file directory | 770 (`rwxrwx---`) |
| Business data files | 640 (`rw-r-----`) |
| Business data file directory | 750 (`rwxr-x---`) |
| Key components, private keys, certificates, and ciphertext directory | 700 (`rwx------`) |
| Key components, private keys, certificates, and encrypted ciphertext | 600 (`rw-------`) |
| Encryption/decryption interfaces and scripts | 500 (`r-x------`) |
