# Chapter 8 Quiz Solutions

## Multiple-Choice Questions

| Question | Answer | Explanation |
| -- | -- | -- |
| 1 | **A** | `msopgen gen -i ops.json -c ai_core-ascend910b -out <dir>` generates a project from the operator prototype |
| 2 | **A** | `bash xxx.run --install-path=${HOME}` installs to `${HOME}/vendors/customize` with user privileges |
| 3 | **B** | `Task Duration(us)` is the operator execution time. In 08.02 it was approximately 85 ms, consistent with the benchmark. |
| 4 | **B** | Doubling seq_len increased runtime by about 4× (85 to 355 ms), consistent with O(S²) complexity |
| 5 | **C** | `mssanitizer -t memcheck` detects out-of-bounds accesses. The 08.02 diagnostic was `illegal write of size 2`. |

## Fill-in-the-Blank Questions

| Question | Answer | Explanation |
| -- | -- | -- |
| 6 | **aclnn** | Use the aclnn interface (`aclnnAttentionCustom`) for a single operator: GetWorkspaceSize, then execute |
| 7 | **4·S²·D** | QKᵀ and AV each take 2·S²·D FLOPs, for 4·S²·D total and O(S²) complexity |
| 8 | **Debug switch (debug_switch)** | msDebug requires a driver debugging channel (`--full` or `/proc/debug_switch`). If it is unavailable in CANNLab, demonstrate the commands. |

## Lab Grading Criteria

1. Correct vectorization of the Stage B inner loop using DataCopy, Cast, Muls, and Add.
2. Regression test reports PASS (maxAbsErr < 1e-2).
3. Before-and-after msProf analysis shows an increase in `aiv_vec_ratio` from approximately 0.
4. Document any environment limitations and alternate steps. Reporting them accurately does not reduce the score.
