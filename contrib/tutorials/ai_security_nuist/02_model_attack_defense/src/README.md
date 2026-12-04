# Chapter Source and Runtime Assets

This directory contains the chapter's project resources. See the course [README](../../README.md) for an overview, learning objectives, supported hardware, and the online environment.

## Contents

```text
src/
├── requirements.txt
├── data/                         # Small GTSRB demo dataset
├── assets/                       # Reference checkpoint, metrics, and detection reports
├── onsite_demo/                  # Shared notebook runtime, configuration, and scripts
├── final_summary.json            # Reference backdoor experiment results
├── dataset.py
├── evaluate.py
├── experiment.py
├── model.py
├── poison.py
├── train.py
└── utils.py
```

The notebooks locate `src/onsite_demo/` relative to the chapter root. The shared runtime resolves `src/data/`, `src/assets/`, and `src/onsite_demo/outputs/`, so these paths work without changing the working directory or setting absolute paths.

## Install Python Dependencies

From the chapter root, run:

```bash
python -m pip install -r src/requirements.txt
```

Use the MindSpore, CANN, and TBE packages provided by the CANNLab image for this lab.

## Lab Demonstration and Cloud Validation

Open `02.01_badnets_attack.ipynb`, `02.02_neural_cleanse_detection.ipynb`,
or `02.03_bnp_defend.ipynb` from the chapter root and follow its instructions. The
`ONSITE_DEMO_PROFILE` environment variable selects the notebook's `RUN_PROFILE`, which defaults to `cloud_live`.
The following commands run the course's controlled backdoor and detection demonstration:

```bash
python src/onsite_demo/scripts/run_full_onsite_demo.py --mode cloud_live --epochs 10 --batch-size 8
python src/onsite_demo/scripts/run_cloud_live_10epoch_acceptance.py --mode cloud_live
```

The ten-epoch check covers the demonstration and detection workflow. Validate BNP separately in its notebook.
Prepare `src/data/train/`, `src/data/test/`, the reference checkpoint, and the reference results
before running. Use compatible MindSpore, CANN, and device versions.

Install `ipywidgets` and `jupyterlab_widgets` in the notebook environment for interactive controls.
If widgets are unavailable, use the notebook's fallback cells.
Interpret detection using the experiment metrics. Backdoor removal requires its own validation.

## Package the Complete Course

Preserve the repository layout:
`contrib/tutorials/ai_security_nuist/README.md` alongside
`02_model_attack_defense/`. A standalone chapter download needs the parent course layout before packaging.

Prepare the data, checkpoint, and reference results, then run from the chapter root:

```bash
python src/onsite_demo/scripts/build_onsite_demo_package.py
python src/onsite_demo/scripts/final_preupload_audit.py
```

The ZIP root is `ai_security_nuist/`, and all three notebooks are under
`ai_security_nuist/02_model_attack_defense/`. For compatibility, the default archive name
is still `ai_model_backdoor_attack_and_detection_cloud_live.zip`. The internal layout is independent of that name.
The archive excludes demo output, caches, `kernel_meta/`, and `offload/`.

## Validation

```bash
python src/onsite_demo/scripts/validate_onsite_demo.py
python src/onsite_demo/scripts/final_preupload_audit.py
```


