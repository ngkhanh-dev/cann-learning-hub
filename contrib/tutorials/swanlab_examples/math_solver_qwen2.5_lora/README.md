# Fine-Tuning a Math Problem Solver on Ascend NPUs

Fine-tune **Qwen2.5-0.5B-Instruct** with **LoRA** on a Huawei Ascend NPU for elementary-school math problems.

## Environment Setup

### Install Dependencies

ModelScope's online environment usually includes these packages. To install them elsewhere, run:

```bash
pip install transformers==5.14.1 modelscope==1.35.4 peft swanlab torch_npu
```

## Notebook Walkthrough

Open `math_solver.ipynb` and follow the sections in order:

1. Project context and workflow
2. Environment and dependencies
3. Dataset exploration and analysis
4. Model download and loading
5. Data preprocessing
6. LoRA configuration and principles
7. Training on an Ascend NPU
8. Model inference
9. Interactive testing

---

## Instructor Guide: Assignments and SwanLab Leaderboards

Instructors can assign this notebook and use SwanLab to compare model quality and training performance after students submit runs.

### Step 1. Create an Organization

1. Sign in to [SwanLab](https://swanlab.cn) and select **Create Space**.
2. Enter an organization name, such as `npu-math-class`, and a display name.
3. Save the organization username to share with students.

### Step 2. Invite Students

1. Open the organization space and go to Management → Members.
2. Select **Invite Members** and copy the invitation link.
3. Share the link and organization username with students.

### Step 3. Configure Student API Keys

On first use, students sign in to SwanLab from the terminal:

```bash
pip install swanlab
swanlab login
```

Paste the API key when prompted. It is available under User Settings → API Key on the SwanLab website.

### Step 4. Submit an Assignment Run

In the notebook SwanLab configuration cell, set `workspace` to the instructor's organization:

```python
swanlab_callback = SwanLabCallback(
    workspace="npu-math-class",              # Instructor's organization
    project="math-solver-homework",          # Shared project for all students
    experiment_name="ZhangSan-2024001",      # Unique student name and ID
    config={
        "model": "Qwen2.5-0.5B-Instruct",
        "lora_r": 8,
        "learning_rate": 1e-4,
        "batch_size": 64,
        "epochs": 5,
    }
)
```

Training metrics are uploaded to the shared project in the organization.

### Step 5. View the Leaderboards

Open the `math-solver-homework` project and select **Table View** to see all student runs.

**Model quality leaderboard**:

| Rank | Experiment | val_loss | accuracy | batch_size | lr |
|------|------|----------|----------|------------|-----|
| 1 | ZhangSan-2024001 | 0.32 | 92.1% | 64 | 1e-4 |
| 2 | LiSi-2024002 | 0.35 | 90.8% | 32 | 1e-4 |
| 3 | WangWu-2024003 | 0.41 | 88.5% | 16 | 1e-4 |

**Training performance leaderboard**:

| Rank | Experiment | Total Time (s) | Throughput (samples/s) | NPU Memory (MB) |
|------|------|-----------|----------------|-------------|
| 1 | ZhangSan-2024001 | 935 | 64.2 | 24500 |
| 2 | LiSi-2024002 | 1870 | 32.1 | 18000 |
| 3 | WangWu-2024003 | 3745 | 16.0 | 12000 |

Select a column header to sort. Use ascending `val_loss` for model quality and descending `perf/throughput_samples_per_s` for throughput.

### Suggested Grading Rubric

| Criterion | Metric | Weight | Purpose |
|------|------|------|------|
| Model quality | Lower `val_loss` | 50% | Core modeling skill |
| Training efficiency | Higher `perf/throughput_samples_per_s` | 30% | NPU optimization |
| Resource use | Lower `perf/npu_memory_MB` | 10% | Resource efficiency |
| Code quality | Completeness of notebook comments | 10% | Instructor review |

### Optional: Tag Assignment Cohorts

Add tags such as `batch-2026-spring` to SwanLab runs to filter leaderboards by semester.

---

## Academic Integrity Checks

Use these checks to investigate whether submitted results match the recorded configuration and actual training.

### Higher-Risk Cases

| Risk | Example | Severity | Check |
|------|------|------|------|
| **Fabricated quality metrics** | Hard-coded `swanlab.log({"val_loss": 0.01})` without actual training | Very high | Cross-check the training trace |
| **Larger model substitution** | Replacing Qwen2.5-0.5B with a 7B or 14B model | High | Verify the `model` configuration in SwanLab |
| **Validation overfitting** | Repeated tuning on the validation set produces misleading validation results and poor generalization | High | Rank on a separate instructor-held test set |
| **Fabricated throughput** | Hard-coded `swanlab.log({"perf/throughput": 9999})` | Medium | Cross-check performance evidence |

### Other Cases

| Risk | Example | Severity | Check |
|------|------|------|------|
| **Copied work** | A copied notebook with a changed experiment_name | Medium | Review the associated Git commit history |
| **Pretrained weight substitution** | Loading other math-trained weights and skipping training | Medium | Request the full training trace |
| **Dataset tampering** | Removing difficult examples | Low | Provide a shared fixed dataset |
| **Misreported batch size** | Running with bs=4 while declaring 64 | Low | Compare the declared settings with runtime logs |

### Review Procedures

#### 1. Cross-Check the Training Trace

SwanLab records loss over training steps. A missing or unusual curve can warrant review. Curve shape alone does not establish whether a run is genuine.

Review the loss curve in the SwanLab run:
- A low val_loss and no training curve warrant checking the actual run and logging code.
- One or two data points may indicate incomplete training or logging.
- A plausible declining curve is consistent with training. Confirm it against other evidence.

#### 2. Validate Performance Measurements

Throughput depends on batch size, model size, and hardware. Use like-for-like settings when checking reported measurements:

```
Estimated throughput ≈ batch size × NPU compute capacity / model computation
```

Check:
- For the course's 0.5B model, batch size 64, and 910B3, the example range is 40–80 samples/s.
- A report of 500 samples/s is outside that reference range and should be investigated using the actual settings and timing.
- Compare `perf/total_time_s` against the recorded training timestamps.

#### 3. Review Complete Submissions

Ask students to submit:
- The complete notebook including executed cell output.
- A Git repository link with the development history.

Check:
- The `model` loader uses Qwen2.5-0.5B.
- `TrainingArguments` agrees with the recorded SwanLab configuration.
- Metrics passed to `swanlab.log()` are measured rather than hard-coded.

#### 4. Evaluate on a Shared Held-Out Test Set

After training, evaluate each submitted checkpoint on the instructor's held-out test set:

```python
# Instructor evaluation script (test set held privately)
for student_checkpoint in all_checkpoints:
    model = load_model(student_checkpoint)
    score = evaluate(model, teacher_test_set)  # Instructor-held test data
    ranking.append((student, score))
```

Use the held-out results for the final ranking to reduce the effect of validation-set overfitting.

#### 5. Verify the SwanLab Configuration

In Table View, cross-check the following:

| Field | Expected | Review Signal |
|--------|--------|----------|
| `config.model` | Qwen2.5-0.5B-Instruct | A different model, such as a 7B or 14B version |
| `config.batch_size` | Matches perf/batch_size | A mismatch warrants checking actual settings |
| Training trace points | Consistent with the total steps and logging interval | Unexpectedly few points warrant checking the run |
| Git commits | At least three in the suggested rubric | A single commit offers limited history and warrants further review |

