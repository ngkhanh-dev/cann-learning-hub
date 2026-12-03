# Developing and Submitting a Course with CANNLab

This guide shows contributors how to develop, validate, and submit a course to cann-learning-hub using the CANNLab cloud development environment.

> **CANNLab supports persistent development. Commit and push to a branch in your fork regularly to protect your work from environment failures or resource reclamation.**

---

## 1. Workflow Overview

Choose a submission path based on the development model and the size of the course:

- Solo developers and smaller courses: Path A. Work on a development branch in your fork and open a pull request (PR) directly against `master`.
- Larger courses or teams: Path B. Collaborate on `test` in your fork, open PRs against upstream `test`, then merge the course into `master` once all chapters are complete.

These paths are recommendations. Multiple contributors can work in a personal fork. The `test` branch is for development integration. Online tutorials use the `master` branch. See the [course release workflow](./course_submission_criteria.md#1-new-tutorial-release-workflow).

The workflow is:

| Step | Action | Details |
| --- | --- | --- |
| 1 | Sign the CLA and fork the repository | Complete the contribution prerequisites and create your fork. |
| 2 | Create and open a CANNLab cloud environment | Request an NPU environment and connect through WebIDE. |
| 3 | Clone the repository and switch branches | Path A: Create a development branch in your fork. Path B: Switch to `test` in your fork. |
| 4 | Develop the course | Follow the directory structure and notebook requirements. |
| 5 | Commit and push | Path A: Push to your development branch. Path B: Push to `test` in your fork. |
| 6 | Validate execution | Run each notebook cell in sequence in every supported environment. |
| 7 | Open a PR | Path A: Target `master` in `cann/cann-learning-hub`. Path B: Target upstream `test`, then merge into `master` when all chapters are complete. |
| 8 | Address review feedback | Revise the content in the environment and update the PR. |

See the [new course submission and release acceptance criteria](./course_submission_criteria.md) for the full requirements. This guide covers the CANNLab workflow.

---

## 2. Prerequisites

### 2.1 Sign the CLA

Follow the [CLA guide](https://gitcode.com/cann/infrastructure/blob/main/docs/cla/cla%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97.md) to sign the Contributor License Agreement before contributing. PRs without a signed CLA cannot be merged.

### 2.2 Fork the Repository

1. On the [cann-learning-hub repository](https://gitcode.com/cann/cann-learning-hub) page, select **Fork** to create a fork in your personal space.

<img src="./images/CANNLab_course_development_guide/fork1.png" alt="fork1" width="700px">

2. Select all branches when forking and note the URL of your fork, for example `https://gitcode.com/<your_username>/cann-learning-hub.git`.

<img src="./images/CANNLab_course_development_guide/fork2.png" alt="fork2" width="700px">

---

## 3. Create and Open a CANNLab Cloud Environment

### 3.1 Open CANNLab

Open the CANN open-source organization at https://gitcode.com/cann.
Select **CANNLab** in the navigation bar.

<img src="./images/CANNLab_course_development_guide/cannlab_entry.png">


> CANNLab offers a **cloud development environment** for A2/A3 and a **950 preview environment** for A5. Choose the environment that matches your course hardware. This guide uses the cloud development environment.

### 3.2 Create an NPU Environment

In the left navigation, select **My Environments**, then **New Environment**.

<img src="./images/CANNLab_course_development_guide/create_env.png">

Choose a configuration for the course's target hardware. The following example uses A2:

<img src="./images/CANNLab_course_development_guide/select_env.png" >


The NPU environment starts automatically after creation. In **My Environments**, you can start, stop, connect to, or delete it, or upgrade its CANN packages.

<img src="./images/CANNLab_course_development_guide/env_running.png">

> If startup reports insufficient resources, try again later.

### 3.3 Connect Through WebIDE

Once the environment starts, select **WebIDE**. You can also connect from VS Code.

<img src="./images/CANNLab_course_development_guide/webide_entry.png">

The interface resembles VS Code and includes source control, extensions, and a terminal.

<img src="./images/CANNLab_course_development_guide/windows.png">

---

## 4. Clone the Repository and Manage Branches

### 4.1 Open a Terminal

In WebIDE, select **Terminal → New Terminal** to open an integrated terminal.

<img src="./images/CANNLab_course_development_guide/terminal.png">

### 4.2 Clone Your Fork

Run the following commands to clone your fork:

```bash
cd /mnt/workspace/gitCode/
git clone https://gitcode.com/<your_username>/cann-learning-hub.git
cd cann-learning-hub
```

### 4.3 Switch to a Development Branch

Choose a branch based on your submission path:

**Path A (direct from a personal fork):** Create a course development branch from your fork's `master` branch:

```bash
git checkout master
git checkout -b dev_course_name
```

**Path B (collaboration on test):** Switch to `test` in your fork and sync it with upstream regularly:

```bash
git checkout test
git pull https://gitcode.com/cann/cann-learning-hub.git test
```

---

## 5. Develop Course Content

### 5.1 Open Your Fork in WebIDE

After cloning, use `Ctrl+K Ctrl+O` in WebIDE to open a folder. Enter `/mnt/workspace/gitCode/` in the dialog:

<img src="./images/CANNLab_course_development_guide/openfile.png">

Choose to open it in the current window:

<img src="./images/CANNLab_course_development_guide/newwin.png">

Your fork appears in Explorer, where you can edit its files.

### 5.2 Choose a Course Directory

- **Official courses:** Place them under `tutorials/`.
- **Community-contributed courses:** Place them under `contrib/tutorials/`.

Use lowercase names with underscores between words, for example `yolov3_inference`.

### 5.3 Directory Structure

Organize the course as follows. This example shows a multi-chapter course under `tutorials/`:

```text
tutorials/
└── course_name/
    ├── README.md                          # Main course README
    ├── 01_chapter_name/
    │   ├── 01.01_chapter_intro.ipynb      # Chapter overview, required first section
    │   ├── 01.02_section_name.ipynb       # Intermediate section
    │   ├── 01.03_chapter_test.ipynb       # Chapter practice, required last section
    │   ├── answer/                        # Solutions to exercises and practical tasks
    │   ├── images/                        # Chapter illustrations
    │   └── src/                           # Project source code
    └── 02_chapter_name/
        ├── 02.01_chapter_intro.ipynb
        ├── 02.02_section_name.ipynb
        ├── 02.03_chapter_test.ipynb
        ├── answer/
        ├── images/
        └── src/
```

Naming rules:

- Use English letters, digits, underscores, and periods in course directories, chapter directories, and filenames.
- Name chapter directories in the `0n_abc` format, such as `01_introduction`.
- Name section notebooks in the `0n.0m_abc.ipynb` format, such as `01.01_chapter_intro.ipynb`.

### 5.4 Write the README.md

The course root `README.md` must include:

- **Course overview:** Describe the content and overall learning objectives.
- **Intended learners:** Specify prerequisites, including prior courses and background knowledge.
- **Supported hardware (required):** List all hardware models on which the course was validated.
- **Validated online environments (required):** List the environments and configurations that passed validation. Specify each **image template and Python kernel version** and identify whether the course supports **GitCode online notebooks** or **CANNLab**.
  - **GitCode online notebooks:** Document support in the README. Maintainers configure the launch links. After the course merges into `master`, open an issue with the course name, directory path, and each `.ipynb` entry point and request the links.
  - **CANNLab:** Document support in the README and link to the [CANNLab environment guide](./CANNLab_env_experience_guide.md).
- **Chapter index:** List chapters in a table with navigation links.

### 5.5 Develop Notebook Content

Every section notebook must include a **section overview**, **tutorial content**, and **exercises or practical work**.

Development requirements:

- **Chapter overview (first section):** Include prerequisites, objectives, chapter contents, and navigation links.
- **Chapter practice (last section):** Include objective questions, such as multiple-choice or fill-in-the-blank questions, and three programming tasks of increasing difficulty: easy, intermediate, and advanced.
- **Tutorial text:** Progress from basic to advanced topics. Explain each new concept, tool, command, or parameter at first use and illustrate where helpful.
- **Runnable code:** Use code cells to create project directories, install dependencies, write code, and run scripts. Learners should be able to complete the steps from the notebook.
- **Practical exercises:** Use code cells to implement, build, and run exercises. Use `%%writefile` for files learners complete and `cat` to display solutions.
- **Source browsing:** When substantial source code lives in `src`, use `cat`, `tree`, or `ls` in the notebook to show key files and structure.

### 5.6 Edit Notebooks in WebIDE

Double-click an `.ipynb` file in Explorer to open the notebook editor. Use the top toolbar to add cells:

- **+Code:** Add a cell for executable code.
- **+Markdown:** Add a cell for text, images, or tables.

<img src="./images/CANNLab_course_development_guide/code.png">

---

## 6. Commit the Code

Use the terminal to commit the course and push it to your fork:

**Path A (direct from a personal fork):** Push to the course development branch:

```bash
git add .
git commit -m "feat: add course name"
git push origin dev_course_name
```

**Path B (collaboration on test):** Push to `test` in your fork:

```bash
git add .
git commit -m "feat: add course name"
git push origin test
```

> Follow Conventional Commits where possible, for example `feat: add the YOLOv3 inference course` or `docs: update the course README`.

---

## 7. Validate Execution

Before submitting, **run every notebook from top to bottom** in each environment supported by the course and verify that it completes without errors:

- **GitCode online notebooks:** Run validation in the GitCode online notebook environment.
- **CANNLab:** Run validation in the cloud development environment or the 950 preview environment.

### 7.1 Open a Notebook

Open the course notebook in its supported environment before validating execution.

#### 7.1.1 Open in a GitCode Online Notebook

Open the [GitCode online notebook link](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/cann_basics&scanFilePath=quick_start/cann_basics/01_ai_basics.ipynb).

Select the plus button next to the tab:

<img src="./images/CANNLab_course_development_guide/new.png" width="600">

Select **Terminal** in the menu:

<img src="./images/CANNLab_course_development_guide/new_terminal.png" width="800">

In the terminal, clone your fork and switch to the development branch: `dev_course_name` for Path A or `test` for Path B.

```bash
cd
rm -rf cann-learning-hub/
git clone https://gitcode.com/<your_username>/cann-learning-hub.git
cd cann-learning-hub/
git checkout dev_course_name  # Path A
# Or
git checkout test           # Path B
```

Open `cann-learning-hub` from the sidebar to view notebooks added on the development branch in your fork.

<img src="./images/CANNLab_course_development_guide/cann-learning-hub_contents.png" width="400">

#### 7.1.2 Open in CANNLab

Follow Section 3 to create and access a CANNLab environment. Connect through WebIDE or VS Code, then double-click the course's `.ipynb` file in Explorer.

### 7.2 Configure the Kernel in WebIDE

**step1:**

Connect through WebIDE. It opens cann-learning-hub by default. Open a course `.ipynb` in Explorer, select **Select Kernel**, and choose **Jupyter**. Note every kernel path in the Jupyter kernel picker. The example paths appear below.
- /bin/python2(Python 2.7.18)
- /usr/bin/python2(Python 2.7.18)
- /usr/local/bin/python(Python 3.11.4)
- /bin/python3(Python 3.8.10)
- /usr/bin/python3(Python 3.8.10)

<img src="./images/CANNLab_course_development_guide/webide_select_kernel_1.png">
<img src="./images/CANNLab_course_development_guide/webide_select_kernel_2.png">

**step2:**

Open the remote WebIDE `settings.json` file and configure `python.defaultInterpreterPath` and `jupyter.kernels.excludePythonEnvironments`.

- `python.defaultInterpreterPath`: Use `/usr/local/bin/python`, or confirm the path with `which python` in the terminal.
- `jupyter.kernels.excludePythonEnvironments`: List every kernel path noted above except the one returned by `which python`.

<img src="./images/CANNLab_course_development_guide/webide_settings_1.png">
<img src="./images/CANNLab_course_development_guide/webide_settings_2.png">
<img src="./images/CANNLab_course_development_guide/webide_settings_3.png">
<img src="./images/CANNLab_course_development_guide/webide_settings_4.png">

Close `settings.json` and refresh WebIDE in the browser with F5.

After configuration, **Python 3.11.4** should appear by default in the top-right kernel selector of each `.ipynb` file.

### 7.3 Configure the Kernel in VS Code

**step1:**

Connect through VS Code. It opens cann-learning-hub by default. Open a course `.ipynb` in Explorer, select **Select Kernel**, and choose **Python Environments**. Note every path in **Select a Python Environment**. VS Code and WebIDE discover kernels independently, so their paths can differ. The example paths appear below.
- /bin/python2(Python 2.7.18)
- /usr/bin/python2(Python 2.7.18)
- /usr/local/bin/python(Python 3.11.4)
- /opt/buildtools/Python-3.11.4/bin/python3(Python 3.11.4)
- /bin/python3(Python 3.8.10)
- /usr/bin/python3(Python 3.8.10)

<img src="./images/CANNLab_course_development_guide/vscode_select_kernel_1.png">
<img src="./images/CANNLab_course_development_guide/vscode_select_kernel_2.png">

**step2:**

Open the remote VS Code `settings.json` file and configure `python.defaultInterpreterPath` and `jupyter.kernels.excludePythonEnvironments`.
- `python.defaultInterpreterPath`: Use `/usr/local/bin/python`, or confirm the path with `which python` in the terminal.
- `jupyter.kernels.excludePythonEnvironments`: List every kernel path noted above except the one returned by `which python`.

<img src="./images/CANNLab_course_development_guide/vscode_settings_1.png">
<img src="./images/CANNLab_course_development_guide/vscode_settings_2.png">
<img src="./images/CANNLab_course_development_guide/vscode_settings_3.png">

Close `settings.json`, open the Command Palette with `Ctrl+Shift+P`, and run `Developer: Reload Window`.

<img src="./images/CANNLab_course_development_guide/vscode_reload_window.png">

After configuration, **Python 3.11.4** should appear by default in the top-right kernel selector of each `.ipynb` file.

### 7.4 Validate Each Cell

After choosing the kernel, run the code cells in order and confirm:

- Every code cell executes without errors.
- Outputs match the expected results.
- The kernel stays active without interruption or restart.

The following example shows a successful code cell run:

<img src="./images/CANNLab_course_development_guide/run_code_cell.png">

<img src="./images/CANNLab_course_development_guide/run_code_cell_success.png">

### 7.5 Record Validation Results

In the PR description, include:

- The hardware model used for validation, such as NPU 910B3.
- The environment, such as the CANNLab template and resource specification.
- Validation results, including whether all notebooks passed and any known issues.

### 7.6 Validate Each Supported Hardware Model

If a course supports multiple hardware models, validate it in the corresponding environment for each:

| Supported hardware | Validation environment | Requirements |
| --- | --- | --- |
| A2 / A3 | CANNLab cloud development environment | All notebooks run from top to bottom without errors. |
| A5 | CANNLab 950 preview environment | All notebooks run from top to bottom without errors. |
| A2 | GitCode online notebook environment | All notebooks run from top to bottom without errors. |

When validation is complete, report the following in the PR for each hardware model:

- Hardware tested, such as NPU 910B3 or NPU 950.
- Runtime environment: CANNLab cloud development, CANNLab 950 preview, or GitCode online notebooks.
- Results for that environment, including whether all notebooks passed and any known issues.

> For courses that support one hardware model, validate its corresponding environment.

### 7.7 Install a Different Python Version

The NPU environment includes `Python 3.11`. Follow these steps to use `Python 3.12` or another version.
Use the environment's bundled `conda` to create an isolated environment:

1. Check whether `conda` is installed.

```bash
conda --version
```

2. Create and activate an isolated `Python 3.12` environment.

```
conda create -n py12 python=3.12 -y
conda activate py12
```

3. Select `py12` as the notebook's execution kernel.

- Open the Command Palette with Ctrl+Shift+P and select **Python: Select Interpreter**.
  
  <img src="./images/CANNLab_course_development_guide/select_interpreter_1.png">

- Choose the newly created py12 interpreter.
  
  <img src="./images/CANNLab_course_development_guide/select_interpreter_2.png">

- Select the notebook kernel.
  
  <img src="./images/CANNLab_course_development_guide/select_interpreter_3.png">

> If the environment lacks conda, install it manually as follows:
> 
> ```
> wget https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease/Miniforge3-Linux-aarch64.sh -O /tmp/miniforge.sh
> bash /tmp/miniforge.sh -b -p /home/developer/miniforge3
> echo 'source /home/developer/miniforge3/etc/profile.d/conda.sh' >> /home/developer/.bashrc
> source /home/developer/miniforge3/etc/profile.d/conda.sh
> ```

### 7.8 Install a Different PyTorch Toolchain Version

> CANNLab NPU environments usually include the PyTorch toolchain. To install a different version, create a Python environment with conda and install it there to preserve system packages.

Use the [Ascend compatibility documentation](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md) to match `TorchNPU` and `Torch`. For image models or image processing, install `torchvision`. For audio processing, install `torchaudio`. Select versions from the [torchvision compatibility table](https://github.com/pytorch/vision/blob/main/README.md#installation) and the [torchaudio compatibility table](https://github.com/pytorch/audio/blob/main/docs/source/installation.rst), then install as follows:

```bash
conda create -n torch-npu python=3.12 -y
conda activate torch-npu
python -m pip install --upgrade PyYAML setuptools
python -m pip install \
  torch==2.10.0 \
  torchvision==0.25.0 \
  torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-npu==2.10.0
```

Use the following commands to test the installation:

```bash
python - <<'PY'
import torch
import torch_npu
import torchvision
import torchaudio

print("torch:", torch.__version__)
print("torch_npu:", torch_npu.__version__)
print("torchvision:", torchvision.__version__)
print("torchaudio:", torchaudio.__version__)
print("NPU available:", torch.npu.is_available())

PY
```

<img src="./images/CANNLab_course_development_guide/torch_npu.png">

Use the information below to select a `torch` toolchain for your `CANN` package version:

| `CANN`  | `Python` | `torch` | `torch_npu` | `torchvision` | `torchaudio` |
| ------- | -------- | ------------- | ----------------- | ------------------- | ------------------ |
| 9.0.0 | 3.11/3.12/3.13   | 2.10.0      | 2.10.0          | 0.25.0            | 2.10.0           |
| 9.1.0 | 3.11/3.12/3.13   | 2.12.0      | 2.12.0          | 0.27.0            | 2.11.0           |
---

## 8. PR Submission and Pre-Merge Checks

### 8.1 Review Before Submission

Before opening a PR, complete these checks to prepare the course for public release:

1. **Check common errors:** Use AI tools to check spelling, formatting, grammar, and links.
2. **Complete the checklist:** Verify every item in the [PR acceptance checklist](./course_submission_criteria.md#5-pr-acceptance-checklist) before opening a PR.
3. **Validate online execution:** Run every notebook to completion without errors in each supported online environment.
4. **Update the repository README:** Add the course overview, intended learners, hardware, environment configuration, and chapter index to the root README.

### 8.2 Open a Pull Request

**Path A (direct from a personal fork):**

1. Open your fork on GitCode and switch to the course development branch, for example `dev_course_name`.
2. Select **Open Pull Request**.
3. Set the target repository to `cann/cann-learning-hub` and the target branch to `master`.
4. Complete the PR template:
   - **Description:** Explain the background, goal, and approach.
   - **Related issue:** Provide the issue URL or ticket number. Enter “None” if there is no related item.
   - **Tests:** Report the hardware, environment, and validation results.
   - **Documentation updates:** Describe changes to the README or other documentation.
   - **Type:** Select **New feature** or the applicable type.
   - **Other information:** Add anything else reviewers need. Enter “None” if there is nothing to add.
5. Submit the PR.

**Path B (collaboration on test):**

1. Open your fork on GitCode and switch to `test`.
2. Select **Open Pull Request**.
3. Set the target repository to `cann/cann-learning-hub` and the target branch to `test`.
4. Complete the PR template as in Step 4 of Path A.
5. Submit the PR.
6. Once all chapters are complete and merged into `test`, follow [Appendix B: Selectively Merge from test into master](./course_submission_criteria.md#appendix-b-selectively-merge-from-test-into-master) to prepare the course files and open the `master` PR.

---

## 9. Course Release Workflow

Courses progress through design, development and validation, acceptance review, and publication on `master`. See the [new course submission and release acceptance criteria](./course_submission_criteria.md#1-new-tutorial-release-workflow) for steps, responsibilities, and review criteria for each path.

Summary:

| Submission path | Workflow | When to use it |
| --- | --- | --- |
| Path A: Direct from a personal fork | Review the syllabus → develop and validate on the fork branch → open a PR to master → complete online testing by a Committer and execute the notebooks on the PR branch → merge and publish on master | Solo developers and smaller courses |
| Path B: Collaboration on test | Review the syllabus → collaborate on test in the fork → open a PR to upstream test and review it against master acceptance criteria → continue development and refinement → open a master PR when all chapters are complete → re-review and public testing → merge and publish | Larger courses and courses with multiple contributors |

> - **Merging test into master:** See [Appendix B: Selectively Merge from test into master](./course_submission_criteria.md#appendix-b-selectively-merge-from-test-into-master) for Path B.
> - **The test branch is for integration.** Its contents may be incomplete at any given time. The public online experience uses `master`.

---

## 10. Address Review Feedback

### 10.1 Review and Revise a PR (Both Paths)

The course lead and Committer review the PR against the acceptance checklist and provide feedback in PR comments.

Make revisions in the original CANNLab development environment. If it is stopped, restart and reconnect. Pushed code remains in the fork. Pull the latest changes as shown below for Path B:

```bash
cd cann-learning-hub
git checkout test
git pull origin test
```

After revising, rerun validation in the corresponding environment, then push the changes. Path A uses `dev_course_name`, and Path B uses `test`.

```bash
git add .
git commit -m "fix: address specific review feedback"
git push origin test
```

The PR updates after the push. Reply to review comments and explain how you addressed them.

### 10.2 Accept and Publish on master

- **Path A:** Before merging the master PR, a Committer tests the online experience and validates execution on the PR branch. Merge and publish once feedback is resolved and validation passes.
- **Path B:** After all chapters are complete and a master PR is open, a Committer tests online, leaves comments, and revalidates. The course team addresses each comment before merging and publishing.

For further changes, follow Section 10.1 and push to the corresponding branch.

---

## 11. Frequently Asked Questions

**Q1. Should I submit to `master` or use `test` first?**

Choose the recommended path for your course:
- Solo developers and smaller courses: Path A. Work on a development branch in your fork and open a PR directly against `master`.
- Larger courses and teams: Path B. Collaborate on `test` in your fork, submit to upstream `test`, and merge into `master` once all chapters are complete.

These paths are recommendations. Multiple contributors can work in a personal fork. The `test` branch is for development integration and `master` provides the online experience. See the [course release workflow](./course_submission_criteria.md#1-new-tutorial-release-workflow).

**Q2. How do I choose a CANNLab configuration?**

Choose the **cloud development environment** for A2/A3 or the **950 preview environment** for A5. Follow the hardware specifications declared in the course README.

**Q3. Will stopping the environment delete my work?**

Commits pushed to your fork remain available. Stopping CANNLab releases compute, and you can continue after restarting. The guide advises frequent commits and pushes because uncommitted changes may need to be recreated.

**Q4. What if the course needs a third-party dataset?**

Document how to download and use it. The course does not need to bundle the dataset.

---

## 12. Related Documents

| Document | Description |
| --- | --- |
| [Contribution Guide](../CONTRIBUTING.md) | Project-wide contribution workflow and requirements. |
| [New Course Submission and Release Acceptance Criteria](./course_submission_criteria.md) | Release workflow, directory requirements, PR checklist, and steps for merging test into master. |
| [CANNLab Environment Guide](./CANNLab_env_experience_guide.md) | CANNLab setup and tutorial execution for learners. |
