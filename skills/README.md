# CANNBot Skills

These skills support CANN operator development exercises and competitions.

## Quick Start

### Open the Cloud Development Environment

1. Open [cann-learning-hub](https://www.gitcode.com/cann/cann-learning-hub) and sign in to GitCode.
2. Select **Cloud Development** or **Colab** to open the online development environment.
3. Run these commands in the terminal:

```bash
git clone https://gitcode.com/cann/cann-learning-hub.git
cd cann-learning-hub
opencode
```

### Ask CANNBot to Implement an Operator

In the opencode chat, enter:

```text
Help me implement the erf operator.
```

CANNBot guides you through the development process.

### Mode A: Manual Download and Submission

This mode is intended for first-time users. Download a starter project from CANNJudge, use CANNBot to implement the operator, then upload your code yourself.

1. Download the starter project from CANNJudge.
2. Ask CANNBot to implement the operator.
3. CANNBot assists with design, implementation, compilation, and testing.
4. Submit the code manually on CANNJudge.

CANNBot requires no login configuration in this mode.

### Mode B: Automated Workflow with RSA Login

With RSA ciphertext configured, CANNBot can handle the workflow from project download through submission. The steps below cover RSA login. The [CANNJudge skill](cannjudge-submit/SKILL.md) documents all supported login methods and session reuse.

#### 1. Generate an RSA Key Pair in the Cloud Terminal

```bash
cd skills/cannjudge-submit
python3 generate_key.py
```

The script generates an RSA-2048 key pair. It writes the private key to `private.pem` and the public key to `public.pem`. Keep the private key on the cloud development server.

#### 2. Copy the Public Key to Your Computer

In the cloud file browser, right-click `public.pem` and select **Download**. You can also print the public key in the cloud terminal and copy it into a local file named `public.pem`.

```bash
cat public.pem
```

#### 3. Encrypt Your Password on Your Computer

Install Python 3 and `pycryptodome` on your computer.

```bash
pip install pycryptodome
```

Copy or download `encrypt_password.py` to your computer, then run:

```bash
python3 encrypt_password.py --public-key public.pem
```

Enter your CANNJudge password at the prompt. The script returns RSA ciphertext. Store it securely. It can be reused while the private key and password remain the same.

#### 4. Log In with the Ciphertext

Open opencode in the repository and ask CANNBot to implement an operator. When it requests the CANNJudge credentials for RSA login, provide your email address and the ciphertext. With this method, the decrypted password is used in memory to call the login API.

The workflow begins with login and project download, then proceeds through design, implementation, compilation, submission, and result lookup.

## Available Skills

### cannjudge-submit

This skill downloads CANNJudge projects, reads the problem specification, guides implementation of general-purpose operators, submits the source, and retrieves results and rankings. It supports RSA-encrypted login.

For the RSA workflow, keep plaintext passwords out of the conversation and retain `private.pem` on the server. Use the decrypted password only for the internal login API call.

When implementing an operator:

- Derive tensor shapes dynamically for the ranks and dimensions supported by the operator.
- Use templates to support the required data types.
- Handle valid attribute values, defaults, and boundaries.
- Support aligned and unaligned transfers, using `DataCopyPad` as needed.
- Cover boundary cases such as empty inputs, single elements, and extreme values where the specification permits them.

```text
cannjudge-submit/
├── SKILL.md              # Skill instructions
├── README.md             # Usage guide
├── cannjudge_cli.py      # CLI with RSA ciphertext login support
├── generate_key.py       # RSA key generation on the server
├── encrypt_password.py   # RSA password encryption on the user's computer
└── example.py            # Usage example
```

### ascendc-ops-project

This skill covers project creation, compilation, packaging, installation, deployment, and testing with the two-stage aclnn API. It includes tiling templates, attributes, `TBuf`, and workspace allocation.

The workflow starts with requirements and the operator prototype. Generate the project, design tiling, implement the host and kernel, build and install the package, then test it. The host implementation covers tiling, `InferShape`, and `InferDataType`. The kernel can use templated classes to support multiple data types.

Follow the prototype exactly for inputs, outputs, attributes, and data types. Inputs carry runtime data, and attributes are fixed at compilation. Preserve the declared input and output lists and their data types.

```text
ascendc-ops-project/
├── SKILL.md                          # Skill instructions
├── references/
│   ├── api_best_practices.md         # API best practices
│   ├── tiling_design.md              # Tiling design guide
│   ├── precision_standard.md         # Accuracy verification criteria
│   └── cmake_guide.md                # CMake configuration guide
├── templates/
│   ├── host_template.cpp            # Host implementation template
│   ├── kernel_template.cpp          # Kernel implementation template
│   ├── op_host_template.cpp         # Host implementation template
│   ├── op_kernel_template.cpp       # Kernel implementation template
│   ├── tiling_header_template.h     # Tiling data structure template
│   ├── tiling_key_template.h        # TilingKey template
│   ├── tiling_template.h            # Tiling template
│   ├── test_main.cpp.template       # Test entry point template
│   ├── test_template.cpp            # Test implementation template
│   ├── build.sh.template            # Build script template
│   ├── CMakeLists.txt.template      # CMake build configuration template
│   └── CMakePresets.json.template   # CMake presets template
└── examples/
    ├── add_custom_example.md        # AddCustom example
    └── clamp_example.md             # Clamp example
```

## How the Skills Work Together

`cannjudge-submit` handles platform interaction, including login, downloads, submissions, and result queries. It relies on `ascendc-ops-project` for tiling design and host and kernel implementation of registry-based operators.

In Mode A, download the project yourself, use `ascendc-ops-project` to implement it, then submit it manually. In Mode B, use `cannjudge-submit` to download the problem and starter project, use `ascendc-ops-project` for implementation, then use `cannjudge-submit` to submit and query the results.

## Prerequisites

- **Both skills** require a CANN development environment and a configured build toolchain.
- **cannjudge-submit** requires a CANNJudge account at https://cannjudge.cn, Python 3, and `requests`. The RSA workflow also requires `pycryptodome`.
- **ascendc-ops-project** requires `msopgen` and a configured NPU driver.

## FAQ

### Do I need a new RSA ciphertext every time?

The same ciphertext can be reused while the server-side `private.pem` and your password remain the same. Store it securely, for example in a password manager.

### What if I lose the key pair?

Generate a new key pair on the server with `python3 generate_key.py`, using a location without old key files, then encrypt the password again on your computer. Ciphertext from the old key pair requires the old private key.

### Why does the platform withhold evaluator test cases?

The platform withholds hidden evaluator cases to assess whether the operator handles the full input range. Use the public cases in the downloaded project for local verification.

### How do I implement a general-purpose operator?

Handle shapes dynamically, use templates for the required data types, and cover valid attributes and boundary cases. See `cannjudge-submit/SKILL.md` for problem-specific constraints and `ascendc-ops-project/SKILL.md` for implementation templates.

### Where do I get the problem specification?

Use `cannjudge-submit` to retrieve the current problem and template from CANNJudge. The current platform specification is authoritative.

### What must match the operator prototype?

All inputs, outputs, and attributes must match the prototype. See `ascendc-ops-project/SKILL.md` for the detailed rules.

### How do I handle float16 precision issues?

Convert float16 values to float32 for intermediate computation, then convert the result back to float16. See section 2.3 of `ascendc-ops-project/SKILL.md`.

### Why does an operator fail on only some cases?

Check whether the implementation covers every supported rank and shape, data type, attribute limit, and unaligned transfer. Compare your implementation with the specification and template described in `cannjudge-submit/SKILL.md`.

## Change History

- 2026-05-01: Added RSA-encrypted login to replace the original plaintext workflow.
- 2026-04-24: Updated the skill to emphasize general-purpose operator design and removed material about accessing evaluation cases.
- 2026-04-24: Added the initial `cannjudge-submit` and `ascendc-ops-project` skills.

## License

These skills follow the CANN community open-source license.

## Contact

Open an issue in the GitCode repository to report problems or suggest improvements.
