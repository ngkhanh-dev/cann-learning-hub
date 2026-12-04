# Community-Contributed Reference Implementations

This directory contains **reference implementations contributed by community developers**. The tutorials in `contrib/tutorials/` provide guided instruction. These case studies present complete engineering workflows in real-world scenarios, from problem analysis and design through implementation and performance tuning.

## Relationship to the Official Reference Implementations

The official implementations are in `reference_practice/` at the repository root. The maintainers publish them with each release. Community developers contribute the implementations in this directory, and maintainers review them before merging. Both follow the same requirements:

- End-to-end reproducibility with explicit inputs, steps, and expected outputs
- Complete source code, build scripts, and usage instructions
- The CANN version and hardware platform used for verification

## Case Studies

| Case study | Description | Link | Status |
|----------|----------|------|------|
| (Awaiting submissions) | — | — | — |

## Contributing

1. Create a subdirectory for your case study here. Use lowercase names with underscores, such as `my_inference_case`.
2. Include a `README.md` covering the overview, environment requirements (CANN, drivers, and hardware), directory structure, execution steps, expected results, and common issues.
3. If the case study uses models or datasets, describe how to obtain them and provide their sizes. Keep large files out of the repository.
4. Verify that the code runs in the documented environment.
5. Submit an issue or pull request and link the corresponding issue. The maintainers will merge the contribution after review.

## Feedback

If you encounter a problem when using a case study:

- Open an issue in this repository.
- Contact Ascend Developer Community technical support.
