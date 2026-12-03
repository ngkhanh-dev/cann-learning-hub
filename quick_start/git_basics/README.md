# Git Fundamentals Course

This course is an introductory general-purpose course on the Git version control system, designed for complete beginners. It is provided in Jupyter Notebook format with interactive online execution support. Starting from the fundamental concepts of version control, the course sequentially covers local operations, branch management, and remote collaboration, accompanied by a quick-reference command cheat sheet, and culminates in the **complete workflow for submitting a Pull Request on GitCode** (starting from forking a repository, covering both the Linux CLI and web-based approaches).

## Course Contents

| No. | Lesson | Overview |
|:---:|--------|----------|
| 1 | [Introduction to Git and Version Control Basics](./01_git_intro.ipynb) | Version control concepts → Origins and core features of Git → Three areas (Desk / Inbox / Filing Cabinet) → Linux installation and initial configuration |
| 2 | [Basic Local Git Operations](./02_git_local.ipynb) | Repository setup → add/status → commit (Conventional Commits, Co-authored-by) → log → diff → Undo operations → .gitignore |
| 3 | [Branch Management](./03_git_branch.ipynb) | Nature of branches (core principles + 3-step bookmark diagram) → Create/switch/delete → Branching models and best practices |
| 4 | [Remote Repository Collaboration](./04_git_remote.ipynb) | Remote repository concepts → HTTPS/SSH cloning → remote management → push/pull/fetch → Tracking branches → Syncing upstream |
| 5 | [Git Command Reference](./05_git_order.ipynb) | Scenario-based command cheat sheet: Setup & Init / Three-Area Workflow / Diff & History / Undo & Reset / Stash / Branch Collaboration / Tags / Remote Sync |
| 6 | [🌟 Complete Fork & PR Workflow on GitCode](./06_gitcode_fork_pr.ipynb) | Fork concept → Web Fork → Linux clone / upstream setup / branch creation → Edit, commit & push → Open PR on web → Handling code review → Merge & cleanup → Web-only workflow → Complete cheat sheet |

> 💡 **Lesson 6 is the centerpiece of this course**, demonstrating the end-to-end workflow from forking a repository to merging a PR on GitCode, covering both the **Linux CLI** and **web-only** paths.

## Core Concepts at a Glance

After completing this course, you should have a solid grasp of the following concepts.

### Three Areas and the Daily Cycle (Lessons 1–2)

Git divides a project into three areas, analogous to document archiving: **Working Directory** (desk) → **Staging Area** (inbox tray) → **Repository** (filing cabinet). The daily cycle is:

```bash
git status              # Check what has changed
git add <file>          # Place changes into the staging tray
git commit -m "msg"     # Archive into the repository (msg follows Conventional Commits)
git log --oneline       # View commit history
```

### A Branch Is Just a Name (Lesson 3)

Branches do not copy code; a branch is simply a movable pointer (bookmark) to a specific commit, and new commits only advance the branch you are currently on. Therefore, creating branches is nearly free, and deleting a branch does not destroy code:

```bash
git checkout -b <name>  # Create and switch to a new branch (most common)
git branch -d <name>    # Delete a branch
```

### Remotes and the Dual-Remote Model (Lesson 4)

`clone` creates a local repository whose default remote is named **origin**. The Fork workflow uses two remotes:

```bash
git remote -v                   # origin = your fork (pushable)
git remote add upstream <url>   # upstream = original repository (fetch-only)
git push -u origin <branch>     # Push to your own fork
```

### Six Steps of Fork + PR (Lesson 6)

The complete open-source contribution journey: **Fork (web) → clone your fork → create branch & edit code → push to fork → open Pull Request → address review until merged**. Key principles:

1. **origin = your fork** (push target), **upstream = original repository** (request merge only via PR)
2. **Always develop on a feature branch**; never modify `master` directly
3. **A PR is bound to its branch**: after addressing review comments, push to the same branch and the PR updates automatically—do not close and reopen it
4. Refer to the [Lesson 5 Command Cheat Sheet](./05_git_order.ipynb) whenever you need additional commands

## Target Audience

- Complete beginners looking to systematically learn Git version control
- Developers with some Git experience who want to learn the Fork + PR workflow on GitCode
- Contributors preparing to submit code to open-source projects (such as `cann-learning-hub`)

## Study Recommendations

1. Follow the lessons in order: Concepts (Lesson 1) → Local operations (Lessons 2–3) → Remote collaboration (Lesson 4) → PR hands-on practice (Lesson 6)
2. Lessons 2–4 and 6 include executable code cells; run them one by one in a Notebook environment for hands-on experience
3. Lesson 5 is a command cheat sheet—no need to read it straight through; bookmark it and refer to it as needed
4. Lesson 6 is the centerpiece; we recommend walking through the full workflow with a real GitCode repository
5. After finishing, try submitting a practice PR to [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub) (e.g., fixing a typo in the documentation)

## Directory Structure

```text
git_basics/
├── README.md                       # Course overview
├── 01_git_intro.ipynb              # Lesson 1: Introduction to Git and Version Control Basics
├── 02_git_local.ipynb              # Lesson 2: Basic Local Git Operations
├── 03_git_branch.ipynb             # Lesson 3: Branch Management
├── 04_git_remote.ipynb             # Lesson 4: Remote Repository Collaboration
├── 05_git_order.ipynb              # Lesson 5: Git Command Reference
├── 06_gitcode_fork_pr.ipynb        # Lesson 6: Complete Fork & PR Workflow on GitCode
└── ...
```
