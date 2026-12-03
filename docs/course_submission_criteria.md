# New Course Submission and Release Acceptance Criteria

Scope: All new or restructured courses being prepared for inclusion in cann-learning-hub.

Purpose: Self-review by PR authors, acceptance review by Committers, and decisions on course inclusion.

---

## 1. New Tutorial Release Workflow

Courses progress through design, development and validation, acceptance review, and publication on `master`. The course team owns content quality, with Committer review at key stages.

### 1.1 Background

**Branch roles**

cann-learning-hub has two long-lived branches:

The public `master` branch is the entry point for learners. It contains completed courses that have passed environment validation.

The `test` branch is a shared integration area for course teams to develop and validate work in progress. It does not provide a public online learning environment.

### 1.2 Submission Paths

| Submission path | Development location | PR target |
| --- | --- | --- |
| Path A: Direct from a personal fork | Development branch in a personal fork | Open a PR directly against `master` in `cann/cann-learning-hub` |
| Path B: Collaboration on test | `test` in a personal fork | Open a PR to upstream `test`, then merge into `master` after all chapters are complete |

The paths differ in where integration takes place. Path A uses a branch in a contributor's fork, separate from the upstream repository. Path B uses the upstream `test` branch as a shared integration point for multiple teams. Choose the path that fits your circumstances:

- Solo developers and smaller courses: Path A. Develop on a branch in your fork and submit directly to `master`.
- Larger courses with multiple developers: Path B. Collaborate on `test` in your fork, submit to upstream `test`, then merge into `master` after all chapters are complete.

Both paths publish completed and validated courses to `master`.

### 1.3 Path A: Submit Directly to master from a Personal Fork

| Step | Main task | Owner | Acceptance criteria |
| --- | --- | --- | --- |
| A1. Design and review the syllabus | Draft the syllabus and review the progression of learning levels internally | Course team | Define the topic, chapter sequence, learning path, audience, beginner-to-advanced competencies, and assessment methods. |
| A2. Develop and validate course content | Develop and run the course on a development branch in a personal fork | Course team | Complete the README, notebooks, solutions, images, and source files according to the syllabus. Run the course successfully on the development branch. |
| A3. Open a PR to master | Complete AI-assisted checks, the checklist, and runtime validation, then open a PR to `cann-learning-hub/master` | Course team | ① Check spelling, formatting, grammar, and links with AI. ② Complete the Section 5 checklist. ③ Run the full course successfully. ④ Update the root README with the course overview, audience, hardware, environment, and chapters. ⑤ Use a consistent notebook style. Include validation results in the PR description. |
| A4. Review and merge | A Committer validates the PR branch, tests online, and leaves feedback. The course team addresses each item, then the course merges into master for release. | Committer and course team | Notebooks run on the PR branch and give reasonable results. All testing and review feedback is resolved. |

### 1.4 Path B: Collaborate on test

| Step | Main task | Owner | Acceptance criteria |
| --- | --- | --- | --- |
| B1. Design and review the syllabus | Draft the syllabus, review competency levels internally, and assign chapters to collaborators | Course team | Same criteria as Step A1. |
| B2. Develop and validate course content | Collaborators develop and validate their assigned chapters on `test` in their forks | Course team | Develop each chapter according to the syllabus and run its notebooks successfully. |
| B3. Open a PR to test | Apply the master quality checks, including AI-assisted checks, the checklist, and runtime validation, then open a PR to `cann-learning-hub/test` | Course team | Same self-review criteria as Step A3. |
| B4. Merge into test | The course lead and Committer review for technical accuracy, chapter logic, teaching depth, basic errors, and execution using master acceptance criteria | Committer and course lead | Apply the master criteria to keep the course ready for release review. Restrict the merge to files belonging to the course. |
| B5. Continue development and refinement | Continue on `test` in the fork and open PRs to upstream `test` | Course team | Add chapters and examples, refine the teaching sequence and structure, and validate changes as needed. The integrated branch may be incomplete while multiple contributors are developing it. |
| B6. Open a PR to master | When all chapters are complete, use Git locally to bring only course files from test into master, resolve conflicts, and open a PR | Course team | Use `git checkout test -- <path>` or copy files locally to exclude unrelated changes. Include validation results and a list of merged files in the PR. See Appendix B. |
| B7. Review and merge | A Committer validates the PR branch, tests online, and leaves feedback. The course team addresses each item, then the course merges into master for release. | Committer and course team | Notebooks run on the PR branch and give reasonable results. All testing and review feedback is resolved. |

### 1.5 Branch Roles and Status

| Branch | Role | Expectations |
| --- | --- | --- |
| `master` | Public release branch | Courses must pass runtime validation on the PR branch and address all Committer feedback. The public online experience uses master. |
| `test` | Integration branch for larger courses and multi-contributor development | The branch may contain incomplete work. The course lead and a Committer apply master criteria when reviewing course PRs to prepare them for release. Merges are limited to the course's files. Public launches use master. |

> Public course entry points become available after all chapters are complete and merged into `master`.

The diagram summarizes both paths and their owners. Use the step tables for review and acceptance requirements.
> For B4, the course lead and Committer apply master acceptance criteria. In A4 and B7, the Committer organizes acceptance review and the course team resolves each item.


```mermaid
flowchart TD
    A[1. Design and review the syllabus] --> B[2. Develop and validate course content]
    B -->|Path A: Direct from a personal fork| D1[A3. Open a PR to master]
    B -->|Path B: Collaborate on test| D2[B3. Open a PR to test]
    D2 --> E2[B4. Merge into test]
    E2 --> F2[B5. Continue development and refinement]
    F2 --> G2[B6. Open a PR to master after completing all chapters]
    D1 --> H[Acceptance review and feedback resolution]
    G2 --> H
    H --> I[Merge into master and publish]

    subgraph course_team [Course team]
        A
        B
        D1
        D2
        F2
        G2
    end

    subgraph lead_review [Committer and course lead]
        E2
    end

    subgraph acceptance [Committer and course team]
        H
        I
    end

    style A fill:#e1f5fe
    style B fill:#e1f5fe
    style D1 fill:#e1f5fe
    style D2 fill:#e1f5fe
    style E2 fill:#fff3e0
    style F2 fill:#e1f5fe
    style G2 fill:#e1f5fe
    style H fill:#f3e5f5
    style I fill:#f3e5f5
```

**Legend**

| Color | Owner | Steps |
| --- | --- | --- |
| 🟦 Blue | Course team | A1, A2, A3; B1, B2, B3, B5, B6 |
| 🟧 Orange | Committer and course lead | B4 |
| 🟪 Purple | Committer and course team | A4, B7 |

---

## 2. Syllabus and Competency Levels

Design the syllabus around how learners build skills. Address the following:

- **Audience:** Who is the course for, and what do they already know?
- **Learning objectives:** What will learners be able to do, and to what level?
- **Course design:** How do the chapters, practical tasks, and milestones progress from basic to advanced?
- **Engagement:** How will examples, interactions, and challenges keep learners involved and give them a sense of progress?

Define a clear progression, such as beginner, intermediate, and advanced. For each level, specify the chapters, core competencies, representative tasks, and assessment methods. Align content and practice with the objectives of any future certification at that level.

The Ascend C operator development series provides the following example. Competency goals, rather than chapter numbers, determine the level.

| Level | Chapters | Competency goals | Assessment |
| --- | --- | --- | --- |
| Beginner | Chapters 1–2 | Understand the basic concepts and learn to develop and invoke kernels and program simple vector operators. | Multiple-choice questions on core concepts. |
| Intermediate | Chapters 3–4 and 7 | Develop operator projects, implement generalized tiling, invoke operators through APIs, use advanced matrix multiplication APIs, and diagnose numerical accuracy issues. | Implement complex vector operators. |
| Advanced | Chapters 5–6 and 8 onward | Develop fused operators, tune performance, and contribute to open-source repositories. | Implement fused operators. |

---

## 3. Course Content Acceptance Criteria

### 3.1 Directory Structure

Organize each course into three levels: course, chapter, and section. Make the structure easy to navigate and maintain.

```text
tutorials/
└── course_name/
    ├── README.md
    ├── 01_chapter_name/
    │   ├── 01.01_chapter_intro.ipynb
    │   ├── 01.02_section_name.ipynb
    │   ├── 01.03_chapter_test.ipynb
    │   ├── answer/
    │   ├── images/
    │   └── src/
    └── 02_chapter_name/
        ├── 02.01_chapter_intro.ipynb
        ├── 02.02_section_name.ipynb
        ├── 02.03_chapter_test.ipynb
        ├── answer/
        ├── images/
        └── src/
```

> Official courses use `tutorials/`. Community contributions use `contrib/tutorials/`. Both follow the same structure and naming rules.

**Naming rules**
- Use English letters, digits, and underscores in directories and filenames. Use periods where required.
- Chapter directory: `0n_abc`, for example `01_introduction`.
- Section notebook: `0n.0m_abc.ipynb`, for example `01.01_chapter_intro.ipynb`.

**Structure**
- Include a main `README.md` in every course root.
- Include multiple notebooks and the `answer/`, `images/`, and `src/` subdirectories in each chapter.


### 3.2 Main README Requirements

The main README is the course entry point and must include the following:

**① Course overview:** Describe the content and overall learning objectives.

**② Intended learners:** State prerequisites such as prior courses and background knowledge.

**③ Supported hardware:** List every validated hardware model so learners can check compatibility.

Example:

```markdown
## Hardware and Software Requirements

| Item | Requirement |
| --- | --- |
| Supported hardware | Atlas A2 Training/Inference Series and Atlas A3 Training/Inference Series |
| CANN version | 9.0.0 or later |
| Python | 3.11 |
```

**④ Validated online environments:** List the configurations that passed validation. See Section 4.

**⑤ Chapter index:** Provide a chapter table with links.

> A Committer configures launch links for courses that support the cann-learning-hub online notebooks. While developing, use `-` in the `Link` column. For other courses, provide links to the course content.


### 3.3 Chapter Structure

Each chapter has several notebooks organized as follows:

**First section: Chapter overview** (for example, `01.01_chapter_intro.ipynb`)
- Prerequisites: Skills, preceding courses or chapters, and environment requirements.
- Objectives: What learners will be able to do afterward.
- Contents: A short description and link for each section.

**Last section: Chapter practice** (for example, `01.03_chapter_test.ipynb`)
- Include objective questions, such as multiple choice or fill-in-the-blank, and three programming tasks: easy, intermediate, and advanced.
  - Easy: Apply one concept by completing or adapting supplied code.
  - Intermediate: Combine concepts and design your own partitioning or tiling.
  - Advanced: Develop a fused operator, optimize performance, or diagnose numerical accuracy.

**Intermediate sections** (organized by topic)
- Include a section overview, tutorial content, and a follow-up exercise or practical task.
- Use multiple-choice or fill-in-the-blank questions for theory and programming tasks for code-based sections.
- Provide answers or reference implementations for every exercise and practical task.


### 3.4 Notebook Content

**① Consistent style:** Use the same style throughout a course. Left-align images and tables, using HTML `<table>` with `text-align:left`. Use heading levels 2–4 only.

**② Tutorial content**
- **Clear progression:** Introduce prerequisites, usage, and examples in that order. Define each new concept before or in the cell where it first appears.
- **Explain first use:** Explain new concepts, tools, commands, and parameters when they first appear.
- **Illustrations:** Include at least one image in each chapter's `images/` directory showing an architecture, workflow, or result. Prefer diagrams for complex architecture, process, data flow, and model structure.
- **Executable examples:** Include complete, runnable code. Create projects, install dependencies, write code, and run scripts in notebook code cells without requiring learners to change directories manually.
- **Source explanations:** Explain the role of key source files. Put larger source trees in `src/`, and display their key structure and contents with commands such as `cat`, `tree`, and `ls`.

**③ Practical exercises**
- Provide independent input data, task instructions, and solutions.
- Carry out the exercise steps in notebook code cells.
- Store projects under the section's directory in `src/` and use `%%writefile` for files that learners need to complete.
- Display solutions with `cat`.


### 3.5 answer, images, and src Directories

| Directory | Purpose |
| --- | --- |
| `images/` | Chapter illustrations |
| `answer/` | Solutions to exercises and practical tasks |
| `src/` | Project source code too large to include inline |

You can create section-specific directories under each using the `0n.0m_abc` naming format.

---

## 4. Validate Online Environments

Validate the course on the online environment for its target hardware so learners can open the notebooks and run them directly. See the [CANNLab course development and submission guide](./CANNLab_course_development_guide.md).

**Supported online environments**
- GitCode online notebooks
- CANNLab
  - Cloud development environment
  - 950 preview environment
  - CPU simulation environment

**Validation requirements**
- Every course must run out of the box without errors in at least one CANNLab environment that **external developers can create**. Internal or local environments do not qualify.
- Validate on the PR branch during review. Path A uses the master PR branch. Path B uses both the test and master PR branches. A Committer confirms the results before merging into master.
- The public online experience uses master. The test branch is for development integration.
- Operator courses and courses using models with fewer than 0.5 billion parameters must also run directly in the cann-learning-hub notebook environment. Determine model size from the configuration or weight-file size declared in the README.
- **Required:** Specify the exact NPU image template and Python kernel version for CANNLab in the main README so developers can reproduce the environment.


Example:

```markdown
## Online Environments

This tutorial supports the following environments:

| Environment | Image template / version | Python kernel | Instructions |
| --- | --- | --- | --- |
| cann-learning-hub online notebook | cann_9.0.0_py3.11-A2-arm | Python 3.11.4 | Open each notebook using the **Run online** link in its table |
| CANNLab cloud development environment | cann_9.0.0_py3.11-A2-arm | Python 3.11.4 | Set up CANNLab with the [CANNLab environment guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md), then run the notebook |

> **Note:** After creating the environment, use `which python` to identify the interpreter and verify the actual kernel version. The same image template should produce consistent results. If the actual version differs from the example, document it in the main README.

> **Note:** For local offline use, install a matching CANN release. Consult the [CANN installation guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html) for your version.
```

## 5. PR Acceptance Checklist

> The course team completes this checklist before opening a PR: before the master PR for Path A and before the test PR for Path B. Every applicable item must pass. You can use AI to help identify issues during the preliminary check.

| No. | Item | Acceptance requirement | Result |
| --- | --- | --- | --- |
| 1 | Naming | Course directories, chapter directories, and filenames use English letters, digits, underscores, and periods. | □ Pass  □ Fail |
| 2 | Chapter names | Chapter directories use the `0n_abc` format. | □ Pass  □ Fail |
| 3 | Section names | Section notebooks use the `0n.0m_abc.ipynb` format. | □ Pass  □ Fail |
| 4 | Main README | Check Section 3.2: ① Course overview. ② Audience, background, and prerequisites. ③ Supported hardware. ④ Validated online environments. ⑤ Chapter table. The README matches the current course. | □ Pass  □ Fail |
| 5 | answer, images, and src | Each chapter contains the `answer`, `images`, and `src` subdirectories. | □ Pass  □ Fail |
| 6 | Chapter overview | The first section lists prerequisites, objectives, content, and links to sections. | □ Pass  □ Fail |
| 7 | Chapter practice | The final section contains objective questions and three programming tasks, one at each difficulty level. See Section 3.3. | □ Pass  □ Fail |
| 8 | Intermediate sections | Each includes an overview, tutorial content, and an exercise or practical task. | □ Pass  □ Fail |
| 9 | Solutions | All exercises and chapter practice tasks have answers or reference implementations in `answer`. | □ Pass  □ Fail |
| 10 | Image references | Each chapter has at least one image in `images`, and notebooks reference images using relative paths. | □ Pass  □ Fail |
| 11 | Consistent style | All notebooks use the same style. Images and tables are left-aligned, tables use HTML `<table>` with `text-align:left`, and headings use levels 2–4. | □ Pass  □ Fail |
| 12 | Code execution | All code outside purely theoretical content runs from top to bottom and produces correct results. | □ Pass  □ Fail |
| 13 | Code separation | Tutorial example code is separate from exercise code. | □ Pass  □ Fail |
| 14 | Source browsing | For source files in `src`, notebooks use tools such as `cat`, `tree`, and `ls` to show key files and explain their structure. | □ Pass  □ Fail  □ Not applicable |
| 15 | Complete workflow | Learners can finish the tutorial without manually locating or editing code in other directories. | □ Pass  □ Fail |
| 16 | Explanatory sequence | The tutorial progresses from prerequisite concepts to usage and examples. Explain new concepts before or in their first cell. | □ Pass  □ Fail |
| 17 | Runtime validation | Run all notebooks successfully in a CANNLab environment that external developers can create. Internal or local environments do not qualify. Include hardware, runtime environment, online environment, and results in the PR description. Path A validates before the master PR. Path B applies the same standard at the test merge and revalidates for the master PR. | □ Pass  □ Fail |
| 18 | CANNLab configuration | The main README specifies the NPU image template, Python kernel version, and a link to the CANNLab environment guide. | □ Pass  □ Fail  □ Not applicable |
| 19 | GitCode notebooks | Operator courses and courses using models with fewer than 0.5 billion parameters run directly in the cann-learning-hub notebook environment. Determine size from the configuration or weight-file size declared in the README. | □ Pass  □ Fail  □ Not applicable |
| 20 | Clear outputs | Remove all code cell outputs before submitting the PR. | □ Pass  □ Fail |

**Self-review:** Record the result for every item, including conditional ones. Once all applicable items pass, the course team may open a PR to `master` for Path A or `test` for Path B.

---

## Appendix A: Upload Course Slide Decks

Slide decks support instructor-led teaching. Follow these upload requirements:

1. **Location:** Store PPT files in `slides/` under the course directory.

   ```text
   course_name/
   └── slides/
       ├── 01_topic_name.pptx
       ├── 02_topic_name.pptx
       └── ...
   ```

2. **Naming:** Use English filenames with a numeric prefix in reading order, in the format `0n_topic_name.pptx`.
3. **File size:** Compress large images and video. Aim for less than 5 MB per slide deck.
4. **Template:** Use the CANN community [PowerPoint template](https://gitcode.com/cann/community/blob/master/templates/ppt_template.pptx).
5. **Main README:** List the slide decks in a table with descriptions, for example:

   ```markdown
   ## Course Content

   | No. | Topic | Summary | Slides |
   |---|---|---|---|
   | 01 | Topic name | Main points | [01_topic_name.pptx](./slides/01_topic_name.pptx) |
   | 02 | Topic name | Main points | [02_topic_name.pptx](./slides/02_topic_name.pptx) |
   ```
   
---

## Appendix B: Selectively Merge from test into master

> This appendix applies to Path B once all course chapters are complete. Path A opens a PR directly from a development branch in the contributor's fork.

In Step B6, bring the course files from `test` to `master` while excluding unrelated changes such as temporary debugging code and test files. If the branches differ substantially, use one of these approaches to prepare the merge locally.

> Use these steps when `test` contains material that should stay out of the release, such as temporary files, test notebooks, or debug scripts.


### Method 1: git checkout (Recommended)

Use `git checkout test -- <path>` to check out only the specified files or directories from `test` into the working tree.

**Prerequisites**
- Pull the latest code locally and switch to `master`.
- Confirm there are no uncommitted changes with `git status`.

**Example**

This example uses `tutorials/sample_course/`:

```bash
# 1. Switch to master and bring it up to date
git checkout master
git pull origin master

# 2. Check out the course directory from test, replacing matching local paths
git checkout test -- tutorials/sample_course/

# 3. Inspect the changes and confirm they are limited to the course
git status

# 4. Commit the changes
git add tutorials/sample_course/
git commit -m "feat: bring sample_course content over from test"

# 5. Push to the remote master branch
git push origin master
```

**Check out only selected files**

```bash
# Bring in only the README and the first chapter
git checkout test -- tutorials/sample_course/README.md
git checkout test -- tutorials/sample_course/01_introduction/
```

**Conflict handling**

If master already contains an older version of the course, inspect any differences that need manual reconciliation after checkout:

```bash
# List files that need review
git status

# Edit the files and retain the intended content
git add path/to/resolved-file
git commit -m "merge: reconcile sample_course changes"
git push origin master
```

**Preview the differences**

```bash
# Compare the course files in test and master
git diff test -- tutorials/sample_course/
```


### Method 2: Copy Files Locally

Use the operating system's file-copy tools to move the selected course files from the `test` working tree to the `master` working tree.

**Example**

```bash
# 1. Switch to test and copy the course files to a temporary directory
git checkout test
mkdir -p /tmp/course_migration
cp -r tutorials/sample_course/ /tmp/course_migration/

# 2. Switch to master
git checkout master
git pull origin master

# 3. Copy course files from the temporary directory into the working tree
cp -r /tmp/course_migration/sample_course/ tutorials/

# 4. Review and commit the changes
git status
git add tutorials/sample_course/
git commit -m "feat: merge sample_course content"
git push origin master
```


### Important Checks

| Item | Details |
| --- | --- |
| ⚠️ Overwrite risk | `git checkout test -- <path>` overwrites matching files in the working tree. Check for uncommitted changes before running it on master. |
| ✅ Pre-check | Run `git status` and confirm the working tree is clean before checkout. |
| 🔍 Preview | Run `git diff test -- <path>` to review differences before bringing the files over. |
| 💡 Alternative command | You can also use `git restore --source=test -- <path>` to restore selected files from test. |
