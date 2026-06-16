---
name: gpu-program-reference
description: Use when answering GPU programming reference questions about CUDA C++ Runtime or Driver APIs, PTX, NVIDIA architecture details, memory hierarchy, Triton, CUTLASS, CuTe C++ or CuTe DSL, Nsight Compute, Nsight Systems, compute-sanitizer, cuda-gdb, or small teaching examples; not for full kernel optimization loops.
---

# GPU Program Reference

## Overview

Use this skill as a local, self-contained reference navigator for GPU programming concepts and APIs. Prefer the bundled references over memory for CUDA, PTX, Triton, CUTLASS/CuTe, CuTe DSL, NVIDIA architecture, and profiling-tool questions.

This skill may answer with small teaching examples. If the user asks to optimize, rewrite, benchmark, or port a real kernel through an evidence-driven loop, switch to `gpu-kernel-ako4all`.

## Scope

Use this skill for:

- CUDA programming model, memory hierarchy, streams, events, graphs, Runtime API, or Driver API questions.
- PTX syntax, instruction semantics, special registers, memory consistency, or inline PTX questions.
- NVIDIA architecture questions for sm89, sm90, sm100, sm103, and sm120.
- Triton, CUTLASS/CuTe C++, or CuTe DSL programming-pattern questions.
- Nsight Compute, Nsight Systems, compute-sanitizer, cuda-gdb, cuobjdump, or NVTX reference questions.
- Learning-oriented examples, such as a minimal shared-memory transpose, a Triton masked load, or a CUDA stream/event snippet.

Do not use this skill as the main workflow for:

- Full kernel optimization or rewrite work with baselines, benchmarks, profiler evidence, or AKO4ALL iteration logs. Use `gpu-kernel-ako4all`.
- Generic PyTorch, driver installation, or environment setup unless the question is specifically about GPU programming APIs or tools.
- Time-sensitive CUDA / NVIDIA feature availability claims when the bundled docs may be stale. In that case, verify against current official NVIDIA documentation.

## Reference Routing

Start with the compact routing file, then descend only into the narrow reference needed for the user's question.

| User question | Read first | Then narrow to |
| --- | --- | --- |
| CUDA C++ kernel concepts, Runtime API, Driver API, PTX | `references/cuda-cpp-kernel-reference.md`, `references/cuda-cpp/cuda-cpp-overview.md` | `references/cuda-cpp/vendored-docs/README.md`, then the specific Runtime, Driver, CUDA guide, PTX, or best-practices file |
| PTX instruction syntax or semantics | `references/cuda-cpp-kernel-reference.md` | `references/cuda-cpp/vendored-docs/ptx-simple/` or `references/cuda-cpp/vendored-docs/ptx-docs/9-instruction-set/` |
| Triton programming patterns | `references/triton-kernel-reference.md`, `references/triton/triton-overview.md` | The matching `references/triton/triton-*.md` topic |
| CUTLASS or CuTe C++ concepts | `references/cutlass-cpp-kernel-reference.md`, `references/cutlass-cpp/cutlass-cpp-overview.md` | Stack-specific architecture files or an external CUTLASS checkout when source examples are needed |
| CuTe DSL Python APIs | `references/cute-dsl-kernel-reference.md`, `references/cute-dsl/cute-dsl-overview.md` | The matching `references/cute-dsl/cute*.md`, `intro.md`, `pipeline.md`, or `utils*.md` file |
| Nsight, sanitizer, debugger, or profiler metric questions | `references/profiling-debugging-reference.md` | `references/cuda-cpp/vendored-docs/ncu-docs/`, `nsys-docs/`, `debugging-tools.md`, or `nvtx-patterns.md` |
| Architecture features or portability | `references/nvidia-architecture-reference.md` | `references/architectures/sm89-optimization-guide.md`, `sm90-optimization-guide.md`, or stack-specific `sm100`, `sm103`, `sm120` guides |
| Kernel template families for learning | `references/kernel-templates.md` | The stack-specific overview for context |
| Build flags, compute-sanitizer, cuda-gdb troubleshooting | `references/troubleshooting.md` | `references/profiling-debugging-reference.md` if profiling/debugging interpretation is needed |

## Search Discipline

Use narrow search before opening large files:

1. Identify the exact API, instruction, metric, architecture, or programming concept.
2. Search the narrowest relevant subdirectory with `rg`.
3. Open only the matching file or a short relevant range.
4. Translate the reference into the user's concrete question.

Never load the whole vendored CUDA documentation mirror into context. The mirror under `references/cuda-cpp/vendored-docs/` is opt-in and about 12 MB.

## Answering Rules

- State which bundled reference files were used.
- Distinguish documented facts from engineering inferences.
- Give concrete paths for APIs, PTX instructions, metrics, or architecture claims.
- Keep examples small and educational. Do not present them as production-optimized kernels unless benchmarked.
- When a question reveals a real performance or correctness investigation, explain the next diagnostic step and recommend `gpu-kernel-ako4all` for the full optimization loop.

## Example Style

For learning questions, a short example is allowed after checking the relevant reference. Prefer one minimal example that teaches the specific concept:

```cuda
__global__ void add_one(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += 1.0f;
}
```

For applied code changes, switch from teaching mode to the target repository's normal development and validation workflow.
