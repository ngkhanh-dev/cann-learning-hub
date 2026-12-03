# New CANN Textbooks

> Based on skill sections 1.2 and 1.3 and `ref/cann_books.md` (August 2026 edition). Each of the two planned textbooks has its own document.

## Textbook List

| File | Textbook | Scope and reference works | Status |
|------|------|----------------|------|
| book1_ascend_c_parallel_programming.md (to be created) | **Textbook 1: Ascend C Parallel Programming** | An authoritative textbook on Ascend operator development, modeled on *Programming Massively Parallel Processors* (PMPP) | Planned |
| book2_ai_chip_and_system.md (to be created) | **Textbook 2: AI Chips and Systems** | An NPU architecture and systems textbook, modeled on texts such as *AI Accelerators* and extending Hennessy and Patterson's material on domain-specific architectures (DSAs) | Planned |

## Textbook Scope and Course Alignment

```
Textbook 1: Ascend C Parallel Programming ↔ 03_new_courses, Course 3: Accelerated Computing ↔ Atomic lessons L4-01–17 / L3
Textbook 2: AI Chips and Systems            ↔ 02_traditional_courses, three-act architecture course ↔ Atomic lessons L4-47–49
```

- **Textbook 1 (programming)** targets operator developers and upper-level students. Its chapters follow the four chapters of Course 3: programming models, parallel patterns, multi-card computing, and acceleration libraries.
- **Textbook 2 (architecture)** targets computer architecture students and chip industry practitioners. It examines what AI workloads demand from computer architectures, moving from workload characterization through the Da Vinci architecture's response and optimization methods to supernodes, including emerging CIM/PIM techniques.

## Chapter Format

Each chapter includes **explanatory text and diagrams**, **runnable labs** that reuse atomic lesson notebooks, and **end-of-chapter exercises** modeled on Teaching Kits and DLI materials.

## Existing Source Material

- The HIT1920 electronic edition of *Heterogeneous Parallel Programming with Ascend C* (<https://gitcode.com/HIT1920/AscendCBook>) can serve as a starting point for Textbook 1.
- The three-act architecture course design in `02_traditional_courses` provides a teaching narrative for Part II of Textbook 2.

## Further Reading (Skill Section 1.4)

| Resource | Link | Purpose |
|------|------|------|
| Ascend C API implementation and examples | <https://gitcode.com/cann/asc-devkit> | API source code, usage examples, and reference operator implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN operator sample repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Reference implementations of operators across domains |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and notebook exercises for the course assignments |
| *Heterogeneous Parallel Programming with Ascend C* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
