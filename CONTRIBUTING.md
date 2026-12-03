# Contributing Guide

We welcome developers to try out and contribute to this project. Before participating in community contributions, please refer to [cann-community](https://gitcode.com/cann/community) to review the Code of Conduct, sign the CLA (Contributor License Agreement), and learn about the source repository contribution workflow.

When preparing local code and submitting a Pull Request (PR), please pay close attention to the following points:

1. When submitting a PR, carefully fill out the PR template with the business background, objectives, and technical design of your changes.
2. If your changes go beyond a simple bug fix—such as adding new tutorials or modifying existing tutorials and code—please open an Issue to discuss the proposal first so that your PR is not rejected. If you are unsure whether your modification qualifies as a "simple bug fix," you are also encouraged to open an Issue for discussion.


Developer contribution scenarios mainly include:

- Reporting bugs
- Suggesting features
- Improving documentation
- Fixing issues
- Contributing new tutorials

## Guidelines for Adding New Tutorials

Thank you for participating in building the CANN Learning Hub and bringing more value to `cann-learning-hub`! To make your contribution process smoother and ensure your proposal aligns well with community needs, please follow the detailed workflow below:

### Submit an RFC to Reach Consensus
Before starting formal development, we recommend submitting an RFC (Request for Comments, submitted by creating an Issue) to discuss design details with other developers and reach consensus. Please include at least the following information in your RFC:
- Background and motivation of the example: e.g., what scenario or need the tutorial addresses and what reference value it provides to other developers;
- Syllabus design: briefly outline the chapter/directory structure of the tutorial (or section hierarchy if it is a single-part tutorial);
- Estimated completion timeline: helps the community track development progress and coordinate subsequent support.

### Submit a PR with Complete Deliverables
Once consensus is reached on the proposal, you can submit the corresponding PR and link it to the previous RFC. To ensure course quality, please include at least the following deliverables in your PR:
- Jupyter notebooks: interactive hands-on courseware developed according to the approved tutorial syllabus;
- Exercise solutions: answers to the hands-on exercises in the teaching notebooks;
- Source code: complete source code covered in the course;
- README documentation: introduces the tutorial background and chapter/directory structure for learners.

### Helpful Reminders for a Smooth Contribution
To avoid minor hurdles during the merge process, please keep the following details in mind:
- Aside from images required by the README or documentation, please do not commit binary files;
- If your example uses third-party datasets, simply document how to download and use them rather than committing the datasets directly;
- If your changes affect shared/common code (not just code isolated to your example), ensure that they pass CI verification;
- If developing your tutorial requires adding or modifying operators, please merge the corresponding operator changes into the operator repository first before proceeding with the tutorial PR;
- Please verify that the LICENSE used by your example is compliant (Apache 2.0 or MIT is recommended) and accurately attribute copyright information.

### Recommended Contribution Directory Structure
Community examples should be merged under the `contrib` directory: course-type contributions (tutorials, Jupyter notebooks, etc.) belong under `contrib/tutorials/`, while case-study contributions (technical blogs, research cases, etc.) belong under `contrib/blogs/`. You may organize your code and documentation following the structure below (lowercase names with words separated by underscores are recommended, e.g., `yolov3_inference`):
```
├── contrib                                     # Directory for developer contributions
|  ├── tutorials                                # Course-type contributions directory
|  |   ├── xxx                                  # Your course name (e.g., yolov3_inference)
|  |   |   ├── 01_xxx                           # First chapter (can be omitted if there is only one chapter)
|  |   |   |   ├── answer                       # answer directory: stores chapter exercise solutions
|  |   |   |   ├── images                       # images directory: stores figures for Jupyter notebooks
|  |   |   |   ├── src                          # src directory: stores course source code
|  |   |   |   ├── xxx.ipynb                    # Chapter Jupyter notebook
|  |   |   |   └── ...                          # Additional chapter Jupyter notebooks
|  |   |   ├── 02_xxx                           # Second chapter (can be omitted if there is only one chapter)
|  |   |   ├── README.md                        # Course README documentation
|  |   |   └── ...                              # Other necessary files (e.g., environment configuration files)
|  |   └── ...                                  # Courses contributed by other developers
|  └── blogs                                    # Case-study contributions directory (technical blogs, research cases, etc.)
│      └── ...                                  # Refer to contrib/blogs/README.md for the directory structure
```

If you have any questions during the contribution process, feel free to reach out in the community. Thank you again for your support—we look forward to your tutorials!
