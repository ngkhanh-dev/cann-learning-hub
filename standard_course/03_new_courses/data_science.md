# Data Science Syllabus

---

## 1. Course Information

| Item | Details |
|------|------|
| **Course title** | Data Science |
| **Course type** | Applied foundations course for a broad audience (major elective, scheduling pending, recommended duration of 16 weeks) |
| **Contact hours** | **24–32 hours recommended** (12–16 theory and 12–16 practice), with six lectures (starting at 2 hours of theory and 2 hours of practice each) and a capstone project |
| **Audience** | Undergraduate and graduate students in data science, AI, and related disciplines, developers moving from other fields, and engineers seeking to master the full data science workflow |
| **Prerequisites** | Basic Python programming. Introductory statistics is optional. |
| **Course slides** | Six slide decks, one per chapter, currently in development |
| **Practice platform** | Python, NumPy/pandas, scikit-learn, PyTorch, torch_npu, AsNumpy, cann-learning-hub for guided practice, and CANNJudge for automated grading |
| **Course scope** | The full data science workflow, from data collection and preprocessing to analysis, modeling, and visualization. Labs incorporate Ascend NPU acceleration through migration by changing a single import. |
| **Completion requirements** | Pass the CANNJudge exercises for each chapter, submit an end-to-end data science capstone project, and pass its defense. |

---

## 2. Learning Objectives and Course Plan

### 2.1 Learning Objectives

| Objective | Expected outcome |
|---------|---------|
| **Knowledge** | ① Explain basic data science concepts, workflows (CRISP-DM), and applications. ② Understand core methods for collecting and preprocessing data, including cleaning, feature engineering, and augmentation. ③ Explain data privacy, algorithmic fairness, and compliance. ④ Understand visualization principles and how to choose charts. ⑤ Explain basic machine learning and neural network principles and classical models. |
| **Practical skills** | ① Complete the full workflow (collection → preprocessing → analysis → modeling → visualization) and produce an analysis report. ② Accelerate data processing and machine learning on an NPU and quantify the gains. ③ Implement classical classification, regression, and clustering models and simple neural networks (MLPs and CNNs). ④ Build a visualization dashboard and present insights effectively. ⑤ Assess ethical risks in data and models and mitigate bias. |
| **Professional practice** | Use data to identify, analyze, and solve problems. Develop awareness of privacy, fairness, and compliance. Apply these skills across domains such as finance, healthcare, retail, and manufacturing. |

### 2.2 Competencies at Completion

By the end of the course, learners will be able to:

- **Explain the workflow**: Describe CRISP-DM and the principles behind data-driven decisions.
- **Process data**: Design and implement data collection, cleaning, feature engineering, and ETL pipelines.
- **Assess risk**: Identify data bias and ethical risks, evaluate fairness, and write an audit report.
- **Communicate visually**: Choose effective charts and interactive dashboards and tell a data story.
- **Build models**: Implement, train, and evaluate classical machine learning models and simple neural networks.
- **Accelerate workloads**: Use AsNumpy and torch_npu to migrate workloads to an NPU by changing a single import and quantify the gains.

### 2.3 Course Plan

| Module | Lecture | Core topics | Deliverable | Atomic lesson mapping |
|------|------|---------|---------|-----------|
| Introduction to data science | 1 | Definition and CRISP-DM workflow, applications, NumPy/pandas/scikit-learn/Matplotlib, mathematical foundations, and the role of NPUs | NPU data pipeline baseline | L1-25 (selected material) |
| Data collection and preprocessing | 2 | Collection, cleaning, feature engineering, augmentation, ETL, and NPU-accelerated preprocessing with tools such as AsNumpy | Fully accelerated preprocessing pipeline | L1-25/26 (selected material), L3-10–13 |
| Data ethics and bias | 3 | Privacy and ownership, sources of bias, demographic parity and equalized odds, de-identification, introductory differential privacy and federated learning, GDPR and the Personal Information Protection Law, and case studies | Data ethics audit report | Industry cases |
| Data visualization | 4 | Visual perception, data-ink ratio, chart selection, Matplotlib/Seaborn/Plotly, Streamlit/Dash dashboards, and data storytelling | Data storytelling report | L1-28 (selected material) |
| Machine learning | 5 | Supervised learning (linear/logistic regression, decision trees, random forests, XGBoost/LightGBM), unsupervised learning (K-means, PCA), evaluation, hyperparameter tuning, SHAP/LIME, and NPU acceleration | Accelerated training comparison report | L1-26/27 (selected material) |
| Neural networks | 6 | Neurons, activations, forward and backward propagation, MLPs, introductory CNNs, training techniques, PyTorch, and torch_npu | Automatically graded training optimization exercise | L1-27/29 (selected material) |

---

## 3. Prerequisites

### 3.1 Required Knowledge

| Category | Requirement |
|------|------|
| Programming | **Basic proficiency** with Python functions, classes, and pip/conda environment management |
| System operation | Basic command-line and Jupyter notebook usage |

### 3.2 Recommended Background

- Introductory statistics, including means, variance, and probability distributions (optional).
- Familiarity with NumPy array operations and pandas DataFrames, used directly in Lectures 1–2.

### 3.3 Environment

- **Online (recommended)** — CANNLab cloud development environment with access to NPU acceleration.
- **Local (optional)** — A Python data science environment with NumPy, pandas, scikit-learn, and Matplotlib. NPU acceleration requires an Ascend environment. Learners can implement the code on a CPU first and run the performance comparison when NPU access is available.

---

## 4. Teaching Schedule and Lecture Slides (6 Lectures, Recommended Within 16 Weeks)

> Slide titles match the course topics and are stored in the corresponding PPT directory. The in-development labels will be updated when the slides are ready.

| Lecture | Topic | Key concepts | Slides |
|------|------|---------|---------|
| 1 | Introduction to data science | Definition and development of data science. CRISP-DM (business understanding → data understanding → data preparation → modeling → evaluation → deployment). Applications in financial risk control, medical diagnosis, retail recommendations, and smart manufacturing. Python tools, linear algebra, statistics, probability, NPU use cases, tensor fundamentals, and NPU data layouts. | Starts at 2h + 2h, slides in development |
| 2 | Data collection and preprocessing | Data acquisition through APIs, database queries, files, and sensors. Missing values, outliers, duplicates, and format standardization. Feature construction, selection, encoding, and scaling. Data expansion, synthetic data, and SMOTE. ETL design, accelerated Python processing with AsNumpy, Math-Python, and Thrust-Python, an NPU preprocessing pipeline, and data quality assessment. | Starts at 2h + 2h, slides in development |
| 3 | Data ethics and bias | Privacy, ownership, and limits on data use. Sampling, measurement, labeling, and historical bias. Group and individual fairness and fairness metrics. De-identification and an overview of differential privacy and federated learning. GDPR, the Personal Information Protection Law, and the Data Security Law. Case studies in hiring discrimination, credit discrimination, and facial recognition bias. A framework for responsible practice. | Starts at 2h + 2h, slides in development |
| 4 | Data visualization | Visual perception, data-ink ratio, and design principles. Charts for comparisons, distributions, relationships, trends, and composition. Matplotlib, Seaborn, and Plotly. Interactive visualizations and dashboards in Streamlit and Dash. Storytelling from data to insights and action, common pitfalls, and NPU-accelerated preprocessing for visualization. | Starts at 2h + 2h, slides in development |
| 5 | Machine learning | Supervised, unsupervised, semi-supervised, and reinforcement learning. Linear and logistic regression, decision trees, random forests, and XGBoost/LightGBM. K-means, hierarchical clustering, and PCA. Cross-validation, confusion matrices, precision/recall/F1, and ROC AUC. Grid, random, and Bayesian hyperparameter search. Feature importance, SHAP/LIME, scikit-learn-style APIs, and NPU acceleration. | Starts at 2h + 2h, slides in development |
| 6 | Neural networks | Artificial neurons, activation functions, forward propagation, and backpropagation. MLP architecture and training. Convolution, pooling, and classical CNN architectures. Initialization, batch normalization, dropout, and learning-rate scheduling. PyTorch fundamentals, NPU training with torch_npu, model evaluation and tuning, and preparation for the Deep Learning course. | Starts at 2h + 2h, slides in development |

---

## 5. Practical Work by Lecture (CANN Learning Hub)

> Each lecture is paired with a guided notebook in cann-learning-hub. The sequence is guided practice → adaptation → independent implementation → automated grading. Practice links will be added when the platform launches.

| Lecture | Practice topic | Tasks | Practice path (cann-learning-hub) |
|------|---------|---------|------------------------------|
| 1 | Environment setup and data exploration | **Easy**: Set up the Python environment and perform basic NumPy and pandas operations. **Intermediate**: Explore and analyze the Titanic and Iris datasets. **Advanced**: Migrate data processing to the NPU with AsNumpy and compare CPU and NPU performance. | `tutorials/data_science` (pending launch) |
| 2 | Data preprocessing and ETL | **Easy**: Perform array operations in AsNumpy and compare usage and performance with NumPy. **Intermediate**: Implement an end-to-end extract → clean → transform → load pipeline for a real dataset. **Advanced**: Migrate the preprocessing pipeline to an NPU, quantify speedup at each stage, and write a performance optimization report. | `tutorials/asnumpy` |
| 3 | Data auditing and fairness | **Easy**: Audit a dataset for potential bias and privacy risks. **Intermediate**: Train a classifier, evaluate fairness metrics across groups, and analyze sources of bias. **Advanced**: Audit a real business case and report risks, impacts, and mitigation measures. | Industry data ethics case library (link pending) |
| 4 | Visualization and data storytelling | **Easy**: Build common charts in Matplotlib or Seaborn. **Intermediate**: Build an interactive dashboard with Streamlit or Plotly. **Advanced**: Develop a complete visual narrative and write an analysis report with insights and recommendations. | Visualization chapter of `tutorials/data_science` (pending launch) |
| 5 | Machine learning modeling | **Easy**: Complete a classification or regression task with scikit-learn. **Intermediate**: Compare logistic regression, random forests, and XGBoost on the same task. **Advanced**: Migrate training to the NPU, compare CPU and NPU training speed and accuracy, and recommend an acceleration approach. | `tutorials/machine_learning` |
| 6 | Introduction to neural networks | **Easy**: Implement an MLP in PyTorch on an NPU to classify MNIST images. **Intermediate**: Implement a CNN for CIFAR-10 classification and compare MLP and CNN performance. **Advanced**: Combine training techniques to reach the target accuracy within the epoch limit and pass CANNJudge. | `tutorials/neural_network` |

---

## 6. Exercises and Assignments (CANNJudge)

> After each lecture, learners reinforce the material using an online question bank or automated grading. Short assignments assess practical outcomes at three levels: guided execution, adaptation, and independent implementation. The capstone is the final course deliverable. **All CANNJudge links for exercises, short assignments, and the capstone are pending** and will be added when the platform launches. See the last column in Section 6.1.

### 6.1 Exercises and Short Assignments by Lecture

> Assignment references come from multiple repositories. Relative paths without a prefix refer to the CANN asc-devkit [examples directory](https://gitcode.com/cann/asc-devkit/tree/master/examples), primarily for operator development. Paths prefixed with `learning-hub:` refer to the [cann-learning-hub repository](https://gitcode.com/cann/cann-learning-hub/), primarily for training, inference, toolchains, and tutorials. Assignments without a reference use an em dash.

| Lecture | Exercises (CANNJudge question bank) | Short assignment (CANNJudge grading) | Assignment reference | CANNJudge link |
|------|------------------------------|------------------------|-------------|---------------|
| 1 | CRISP-DM and basic data science concepts | Establish a pipeline baseline by comparing AsNumpy data processing on CPU and NPU | learning-hub: `tutorials/data_science` (pending launch) | Pending |
| 2 | Data cleaning and feature engineering methods | Migrate the full ETL pipeline to an NPU and report speedup at each stage | learning-hub: `tutorials/asnumpy` | Pending |
| 3 | Sources of bias and fairness metrics | Write a data ethics audit report covering risks, impacts, and mitigation | Industry data ethics case library (link pending) | Pending |
| 4 | Chart selection and visualization pitfalls | Tell a data story with complete visualizations, insights, and recommendations | learning-hub: visualization chapter of `tutorials/data_science` (pending launch) | Pending |
| 5 | Supervised and unsupervised learning and evaluation metrics | Compare CPU and NPU training speed and accuracy and recommend an acceleration approach | learning-hub: `tutorials/machine_learning` | Pending |
| 6 | Neural network fundamentals and training techniques | Reach the target accuracy within the epoch limit | learning-hub: `tutorials/neural_network` | Pending |

### 6.2 Capstone Project

| Assignment | Status | Description | Grading criteria |
|------|------|------|--------|
| **Capstone project** | **Required** | Complete an end-to-end data analysis and modeling project for a specific business scenario. | Topic relevance 20%, data processing quality 20%, modeling and analysis 30%, visualization and reporting 20%, presentation and defense 10% |

**Suggested project areas**

| Area | Example topics |
|------|------|
| Industry data analysis | Financial risk analysis, healthcare data analysis, retail customer profiling, manufacturing quality analysis |
| Data product development | Interactive data dashboards, visualization dashboards, data API services |
| Predictive modeling | Sales forecasting, churn prediction, anomaly detection, recommender system prototypes |
| Data ethics auditing | Ethical auditing and fairness assessment of a dataset or model |

---

## 7. Study Guidance

### 7.1 Suggested Pace

- **Foundations (Lecture 1)** — Set up the environment, understand the field as a whole, and learn the basic Python data science tools.
- **Data (Lectures 2–3)** — Study data collection, preprocessing, and ethical auditing. This work determines the quality of later modeling.
- **Presentation (Lecture 4)** — Learn visualization and storytelling to communicate data insights effectively.
- **Modeling (Lectures 5–6)** — Use machine learning and neural networks to move from analysis to predictive decisions.
- Complete the corresponding lab immediately after each lecture. Pay particular attention to the single-import migration to an NPU and measure the speedup.

### 7.2 Keys to Success

1. **Invest in data quality**. The cleaning and auditing work in Lectures 2–3 directly affects modeling results in Lectures 5–6.
2. **Measure NPU acceleration**. Record CPU and NPU performance after every single-import migration.
3. **Choose a capstone topic early**. Select a topic in Week 4, finish collection and preprocessing in Week 8, complete modeling and analysis in Weeks 10–12, finish the visualizations and report in Weeks 13–14, and defend the project in Weeks 15–16.
4. **Use public datasets**. Kaggle and the UCI Machine Learning Repository provide datasets for practice and capstone work.
5. **Review mathematics as needed**. The course explains key ideas intuitively, and labs emphasize engineering implementation. Consult references when mathematical questions arise.

### 7.3 Further Study

After completing the course, learners can pursue the following paths:

| Area | Recommended path | Goal |
|------|---------|------|
| **Deep learning** | Continue to Course 5, Deep Learning, covering CNNs, RNNs, Transformers, object detection, reinforcement learning, and generative models | End-to-end deep learning skills |
| **Advanced NPU acceleration** | Advanced AsNumpy usage, torch_npu migration, and performance tuning | NPU acceleration across the data and training pipeline |
| **Data engineering** | ETL platforms, data warehouses, and data pipeline orchestration | Data engineering skills |
| **Domain-specific data intelligence** | Continue to Course 2, Ascend AI and Data Intelligence for Complex Systems | Develop data intelligence solutions for industry |

---

## 8. Further Reading

| Resource | Link | Purpose |
|------|------|------|
| CANN community | <https://gitcode.com/cann> | Open-source CANN code and documentation |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN operator sample repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Reference implementations of operators across domains |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and notebook exercises for practical assignments |
| Official scikit-learn, pandas, and PyTorch documentation | <https://scikit-learn.org>, <https://pandas.pydata.org>, <https://pytorch.org> | Learn the data science toolchain |
| Public datasets | <https://www.kaggle.com>, <https://archive.ics.uci.edu> | Datasets for practice and capstone projects |
