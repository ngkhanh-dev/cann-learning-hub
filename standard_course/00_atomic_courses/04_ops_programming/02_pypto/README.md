# 4.2 PyPTO Operator Programming (L4-50–60, 11 Courses)

> Corresponds to Section 4.2 (PyPTO Operator Programming track) of the [Atomic Courses Overview](../../README.md) and the plan in [directory.md](../../directory.md); Pro textbooks and slides are located in [pypto_pro/](./pypto_pro/).

This directory contains the completed PyPTO Pro textbook (L4-50–60, 11 chapters, 65 notebooks), 11 accompanying chapter slide decks ([pypto_pro/slides/](./pypto_pro/slides/)), and legacy PyPTO foundational slides. The Pro textbook starts from heterogeneous computing and your first kernel, covers Tile/Reg, SIMD/SIMT, memory and synchronization, fusion, and performance tuning, and concludes by tying the full development workflow together through single-head SDPA and Gated-KV SDPA. The pedagogical goal is to understand operator dataflow, produce a correct implementation, and then optimize based on measured results.

This track is designed for operator developers with foundational knowledge of Python, tensor operations, and Linux. The course introduces all concepts required by Pro independently and does not require prior completion of a Tensor programming course; for the existing Tensor course, see the [PyPTO Operator Development Tutorial](../../../../tutorials/pypto_development/README.md). This course does not depend on the `pypto-gym` runtime environment; case studies in extended readings are provided for source-code comparison.

## Target Environment

<table style="margin-left:0; margin-right:auto; text-align:left;">
<tr><th style="text-align:left;">Item</th><th style="text-align:left;">Target</th></tr>
<tr><td>Hardware</td><td>Ascend 950PR / 950DT</td></tr>
<tr><td>CANN / PyPTO</td><td>CANN 9.2.0 or later, with bundled PyPTO (0.3.0 or later)</td></tr>
<tr><td>Python</td><td>3.12 or later</td></tr>
<tr><td>CANNLab</td><td>950 Early-Access Experience Environment (A5)</td></tr>
<tr><td>gitcode Online Notebook</td><td>Not currently applicable (950 Only)</td></tr>
</table>

For environment setup, refer to the [CANNLab Environment Experience Guide](../../../../docs/CANNLab_env_experience_guide.md). Once the matching environment is ready, open each notebook from its corresponding chapter directory so that relative paths to `answer/` and `images/` resolve properly; follow the navigation in each chapter overview, and execute the environment setup cell in each section first.

## Online Experience Environment

This course supports the following online experience environment:

<table style="margin-left:0; margin-right:auto; text-align:left;">
<tr><th style="text-align:left;">Experience Environment</th><th style="text-align:left;">Image Template / Version</th><th style="text-align:left;">Python Kernel</th><th style="text-align:left;">Notes</th></tr>
<tr><td>CANNLab 950 Early-Access Experience Environment (A5)</td><td>cann_9.0.0-beta.2-py3.12-a5</td><td>Python 3.12</td><td>Refer to the <a href="../../../../docs/CANNLab_env_experience_guide.md">CANNLab Environment Experience Guide</a> to create an environment and run notebooks; gitcode Online Notebook is not currently applicable (950 Only)</td></tr>
</table>

## Pro Chapter Navigation

<table style="margin-left:0; margin-right:auto; text-align:left;">
<tr><th style="text-align:left;">Course ID</th><th style="text-align:left;">Chapter Entry</th><th style="text-align:left;">Key Topics</th></tr>
<tr><td>L4-50</td><td><a href="./pypto_pro/01_pypto_pro_introduction/01.01_chapter_intro.ipynb">01 Quick Start</a></td><td>Heterogeneous computing, 950 architecture, execution domains, and first kernel</td></tr>
<tr><td>L4-51</td><td><a href="./pypto_pro/02_pypto_pro_simd_programming_model/02.01_chapter_intro.ipynb">02 SIMD Programming Model</a></td><td>Kernel functions, Tensor/Tile, memory movement, buffering, synchronization, and JIT</td></tr>
<tr><td>L4-52</td><td><a href="./pypto_pro/03_pypto_pro_simd_vector_operator/03.01_chapter_intro.ipynb">03 SIMD Vector Operators</a></td><td>Reg/Tile computation, reduction, broadcasting, and mode selection</td></tr>
<tr><td>L4-53</td><td><a href="./pypto_pro/04_pypto_pro_simd_matmul_operator/04.01_chapter_intro.ipynb">04 SIMD Matrix Operators</a></td><td>Cube, fractal layout, multi-core execution, and dynamic tail blocks</td></tr>
<tr><td>L4-54</td><td><a href="./pypto_pro/05_pypto_pro_simd_fused_operator/05.01_chapter_intro.ipynb">05 SIMD Fused Operators</a></td><td>Cube/Vector dataflow, fusion patterns, synchronization, and buffering</td></tr>
<tr><td>L4-55</td><td><a href="./pypto_pro/06_pypto_pro_simt_programming_model/06.01_chapter_intro.ipynb">06 SIMT Programming Model</a></td><td>Thread hierarchy, indexing, launch configuration, shared data, and branching</td></tr>
<tr><td>L4-56</td><td><a href="./pypto_pro/07_pypto_pro_simt_operator/07.01_chapter_intro.ipynb">07 SIMT Operators</a></td><td>Gather, atomic operations, and debugging</td></tr>
<tr><td>L4-57</td><td><a href="./pypto_pro/08_pypto_pro_debug_and_optimization/08.01_chapter_intro.ipynb">08 Debugging &amp; Optimization</a></td><td>Functional fault localization, sanitizer, performance profiling, and pipelining</td></tr>
<tr><td>L4-58</td><td><a href="./pypto_pro/09_pypto_pro_simd_simt_hybrid/09.01_chapter_intro.ipynb">09 SIMD/SIMT Collaboration</a></td><td>Staged design, irregular selection, and collaboration overhead</td></tr>
<tr><td>L4-59</td><td><a href="./pypto_pro/10_pypto_pro_sdpa_practice/10.01_chapter_intro.ipynb">10 SDPA Practice</a></td><td>Single-head specification, online softmax, tiling, and accuracy acceptance</td></tr>
<tr><td>L4-60</td><td><a href="./pypto_pro/11_pypto_pro_gated_kv_sdpa_practice/11.01_chapter_intro.ipynb">11 Gated-KV SDPA Practice</a></td><td>Deterministic block selection, original-position causal mask, and sparse/dense collaboration</td></tr>
</table>

## Slides

Pro chapter PPT slide decks (one per course, 11 in total) are located in [pypto_pro/slides/](./pypto_pro/slides/), named to match the chapter directories:

<table style="margin-left:0; margin-right:auto; text-align:left;">
<tr><th style="text-align:left;">No.</th><th style="text-align:left;">Topic</th><th style="text-align:left;">Key Topics</th><th style="text-align:left;">Slides</th></tr>
<tr><td>01</td><td>Quick Start</td><td>Heterogeneous computing, 950 architecture, execution domains, and first kernel</td><td><a href="./pypto_pro/slides/01_pypto_pro_introduction.pptx">01_pypto_pro_introduction.pptx</a></td></tr>
<tr><td>02</td><td>SIMD Programming Model</td><td>Kernel functions, Tensor/Tile, memory movement, buffering, synchronization, and JIT</td><td><a href="./pypto_pro/slides/02_pypto_pro_simd_programming_model.pptx">02_pypto_pro_simd_programming_model.pptx</a></td></tr>
<tr><td>03</td><td>SIMD Vector Operators</td><td>Reg/Tile computation, reduction, broadcasting, and mode selection</td><td><a href="./pypto_pro/slides/03_pypto_pro_simd_vector_operator.pptx">03_pypto_pro_simd_vector_operator.pptx</a></td></tr>
<tr><td>04</td><td>SIMD Matrix Operators</td><td>Cube, fractal layout, multi-core execution, and dynamic tail blocks</td><td><a href="./pypto_pro/slides/04_pypto_pro_simd_matmul_operator.pptx">04_pypto_pro_simd_matmul_operator.pptx</a></td></tr>
<tr><td>05</td><td>SIMD Fused Operators</td><td>Cube/Vector dataflow, fusion patterns, synchronization, and buffering</td><td><a href="./pypto_pro/slides/05_pypto_pro_simd_fused_operator.pptx">05_pypto_pro_simd_fused_operator.pptx</a></td></tr>
<tr><td>06</td><td>SIMT Programming Model</td><td>Thread hierarchy, indexing, launch configuration, shared data, and branching</td><td><a href="./pypto_pro/slides/06_pypto_pro_simt_programming_model.pptx">06_pypto_pro_simt_programming_model.pptx</a></td></tr>
<tr><td>07</td><td>SIMT Operators</td><td>Gather, atomic operations, and debugging</td><td><a href="./pypto_pro/slides/07_pypto_pro_simt_operator.pptx">07_pypto_pro_simt_operator.pptx</a></td></tr>
<tr><td>08</td><td>Debugging &amp; Optimization</td><td>Functional fault localization, sanitizer, performance profiling, and pipelining</td><td><a href="./pypto_pro/slides/08_pypto_pro_debug_and_optimization.pptx">08_pypto_pro_debug_and_optimization.pptx</a></td></tr>
<tr><td>09</td><td>SIMD/SIMT Collaboration</td><td>Staged design, irregular selection, and collaboration overhead</td><td><a href="./pypto_pro/slides/09_pypto_pro_simd_simt_hybrid.pptx">09_pypto_pro_simd_simt_hybrid.pptx</a></td></tr>
<tr><td>10</td><td>SDPA Practice</td><td>Single-head specification, online softmax, tiling, and accuracy acceptance</td><td><a href="./pypto_pro/slides/10_pypto_pro_sdpa_practice.pptx">10_pypto_pro_sdpa_practice.pptx</a></td></tr>
<tr><td>11</td><td>Gated-KV SDPA Practice</td><td>Deterministic block selection, original-position causal mask, and sparse/dense collaboration</td><td><a href="./pypto_pro/slides/11_pypto_pro_gated_kv_sdpa_practice.pptx">11_pypto_pro_gated_kv_sdpa_practice.pptx</a></td></tr>
</table>

- Legacy foundational slides: [PyPTO Fundamentals](./01_pypto_basic_3.1.pptx) (foundational slide material for PyPTO Tensor programming).
