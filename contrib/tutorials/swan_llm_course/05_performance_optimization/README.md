<div align="center" style="border: 1px solid #eee; padding: 20px; border-radius: 10px; margin-bottom: 20px; max-width: 320px; margin-left: auto; margin-right: auto;">

![SwanLab](../images/swanlab.png)

A joint course by SwanLab and the CANN community

</div>

---

# Chapter 05. Performance Tuning

## Chapter Overview

This 45–60 minute chapter bridges the LLM course and Ascend C operator development. It is intended for students who have completed the SFT and LoRA workflow in Chapter 02.
Use Amdahl's law to explain how a roughly 7× operator speedup translates to approximately 1.5× end-to-end speedup. Integrate an existing fused Ascend C kernel into Qwen3, measure the speedup, and learn when developing a kernel of your own is useful.

## Planned Sections

| Section | Title | Status |
|------|------|------|
| 05.01 | Performance Tuning and Amdahl's Law | In development |
| [05.02](./05.02_swan_rmsnorm_acceleration.ipynb) | Accelerating Qwen3 Fine-Tuning with the SwanRmsNorm Ascend C Operator | Published |
| 05.03 | Chapter Summary: From Operator Integration to Kernel Development | In development |
