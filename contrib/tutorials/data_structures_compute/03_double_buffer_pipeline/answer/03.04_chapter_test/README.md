# 03.04 Chapter Exercise Solution

Modify <code>student_pipeline.h</code> to use 2 physical buffers and implement pipeline priming, prefetch, writeback of the previous result, and the final drain. This directory contains the complete reference implementation in <code>student_pipeline.h</code>.

The implementation should pass the following checks:

- Host-side MockPipeline scheduling for <code>tileCount=1, 2, 7</code>.
- A clean Ascend C build.
- Rejection of all four classes of invalid parameters.
- Full-output correctness checks on the NPU for all four cases.
- Metric fields <code>buffer_num=2</code>, <code>queue_depth=1</code>, and <code>schedule=prefetch</code>.
