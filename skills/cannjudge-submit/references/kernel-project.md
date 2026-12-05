# npu_kernel_dev Kernel Projects

This workflow was verified against the CANNJudge page code and the downloaded Add project on 2026-09-10, including submission and evaluation.
The [Add problem](https://cannjudge.cn/hc_cann_codelabs/cann/add) is an example. Read the files and signatures from the current template for each problem.

## Download and Identify the Project

- `GET /api/problems/{id}` identifies this project type with `code_template == "npu_kernel_dev"`.
- `GET /api/problems/{id}/template?userId=...` returns `data.files`, whose entries contain `path`, `content`, and `editable`.
- `GET /api/problems/{id}/package?userId=...` returns the complete project ZIP. Retain the build files and local tests.

The Add project's root directory contains:

```text
CMakeLists.txt         Read-only build configuration
kernel.asc            Editable kernel and run_kernel entry point
main.asc              Read-only local runner
data_utils.h          Read-only I/O helpers
run.sh                Read-only execution script
scripts/              Read-only data generation, golden reference, and validation scripts
```

The platform's main program includes `kernel.asc`. Leave out a separate `main()`, an include guard, and `#pragma once`.
The framework defines `TensorInfo` and `TensorGroupInfo`. Add uses this signature:

```cpp
extern "C" void run_kernel(
    GM_ADDR x1, const TensorGroupInfo& info_x1,
    GM_ADDR x2, const TensorGroupInfo& info_x2,
    GM_ADDR y, const TensorGroupInfo& info_y,
    int64_t availableCoreNum, aclrtStream stream);
```

Read each problem's inputs, outputs, and attributes from its template. The signature above is specific to Add.
Use the dtype encoding from the template, such as 0 for float32, 1 for float16, and 5 for int32. The `ge::DataType` enum uses its own encoding.
The host uses the shape, dtype, and `availableCoreNum` for tiling and launches the NPU kernel on the supplied stream. The computation runs on the NPU.

## Submission File Rules

Submit a `files` array whose entries contain only a relative `path` and UTF-8 `content`.
Include all editable files from the current online template. Valid root-level `.asc` and `.h` helpers are also allowed.
File names must be 1 to 128 characters. Start with a letter, digit, or underscore. Subsequent characters may also include hyphens and periods.
Exclude `judge.asc`, `main.asc`, `data_utils.h`, build and test artifacts, logs, binaries, and session credentials.
If a read-only file has been modified, the CLI stops. Restore it from the original template before retrying.
The CLI also stops if the metadata's `problem_id` differs from the target, which prevents submissions to the wrong problem when names collide.

```json
{
  "problemId": "PROBLEM_ID",
  "userId": "CURRENT_SESSION_USER_ID",
  "files": [
    {"path": "kernel.asc", "content": "Kernel source"},
    {"path": "add_tiling.h", "content": "Helper header source"}
  ]
}
```

Send the payload to `POST /api/submissions/submit` and read `data.submissionId` from the response.
Submit kernel projects through `files` using their native layout. The `op_host` and `op_kernel` directories and the legacy `kernel_cpp` field belong to registry-based projects.

## SDK Example

```python
from cannjudge_cli import CANNJudgeClient

client = CANNJudgeClient()
client.load_session()
problem = client.resolve_problem("https://cannjudge.cn/hc_cann_codelabs/cann/add")
directory = client.download_package(problem['_id'], './fresh-output', include_metadata=True)
# Finish editing the editable source before preparing the submission.
payload = client.prepare_submission(problem['_id'], directory)
submission_id = client.submit_payload(payload)
result = client.wait_for_result(submission_id)
client.save_session()
```

Report completion once the status is `Pass` or `Accepted` and every test case has passed. Save the submission ID so that queries can resume later. If the outcome of a POST is unknown, check existing submissions before sending another.
The Add template's local `main.asc` runs only the first public example. Report the 15 platform test cases and any additional boundary checks separately.
