# GPU Program Reference

A self-contained GPU programming reference skill for CUDA C++, PTX, NVIDIA GPU
architecture, Triton, CUTLASS/CuTe, CuTe DSL, and NVIDIA profiling/debugging
tools.

This repository is designed for reference lookup and learning-oriented answers.
For full kernel optimization loops with baselines, profiling, iteration logs, and
benchmark evidence, use `gpu-kernel-ako4all` instead.

中文文档: [README.zh-CN.md](README.zh-CN.md)

## What It Covers

- CUDA C++ programming model, Runtime API, Driver API, streams, events, graphs,
  memory hierarchy, and build/debugging basics.
- PTX syntax, instruction semantics, special registers, memory consistency, and
  inline PTX lookup.
- NVIDIA architecture notes for `sm89`, `sm90`, `sm100`, `sm103`, and `sm120`.
- Triton kernel programming patterns and teaching examples.
- CUTLASS/CuTe C++ and CuTe DSL reference navigation.
- Nsight Compute, Nsight Systems, compute-sanitizer, cuda-gdb, cuobjdump, and
  NVTX reference material.

## Repository Layout

```text
.
├── SKILL.md
├── agents/
│   └── openai.yaml
└── references/
    ├── cuda-cpp-kernel-reference.md
    ├── cuda-cpp/
    │   └── vendored-docs/
    ├── triton-kernel-reference.md
    ├── triton/
    ├── cutlass-cpp-kernel-reference.md
    ├── cutlass-cpp/
    ├── cute-dsl-kernel-reference.md
    ├── cute-dsl/
    ├── nvidia-architecture-reference.md
    ├── profiling-debugging-reference.md
    ├── kernel-templates.md
    ├── troubleshooting.md
    └── source-attribution.md
```

`SKILL.md` is the entry point. It routes questions to the compact reference
files first, then into the narrower bundled documents only when needed.

## Installation

Clone or copy the repository into your skills directory:

```bash
git clone git@github.com:Stone749990226/gpu-program-reference.git \
  ~/.claude/skills/gpu-program-reference
```

If you already have the directory, update it with:

```bash
cd ~/.claude/skills/gpu-program-reference
git pull
```

## Usage

Ask your agent to use `gpu-program-reference` for GPU programming reference
questions, for example:

- "Use gpu-program-reference to explain CUDA stream ordering."
- "Use gpu-program-reference to look up PTX `cp.async` semantics."
- "Use gpu-program-reference to compare Nsight Compute occupancy metrics."
- "Use gpu-program-reference for a minimal Triton masked load example."

When answering, the skill should:

- Prefer bundled references over memory.
- Search narrowly before opening large vendored documentation.
- State which reference files were used.
- Separate documented facts from engineering inference.
- Keep examples small unless the user explicitly asks for production code.

## Reference Routing

Start from these compact files before descending into larger documents:

- CUDA C++ / Runtime / Driver / PTX:
  `references/cuda-cpp-kernel-reference.md`,
  `references/cuda-cpp/cuda-cpp-overview.md`
- Triton:
  `references/triton-kernel-reference.md`,
  `references/triton/triton-overview.md`
- CUTLASS / CuTe C++:
  `references/cutlass-cpp-kernel-reference.md`,
  `references/cutlass-cpp/cutlass-cpp-overview.md`
- CuTe DSL:
  `references/cute-dsl-kernel-reference.md`,
  `references/cute-dsl/cute-dsl-overview.md`
- Profiling and debugging:
  `references/profiling-debugging-reference.md`
- Architecture:
  `references/nvidia-architecture-reference.md`
- Troubleshooting:
  `references/troubleshooting.md`

The CUDA / PTX / profiler documentation mirror under
`references/cuda-cpp/vendored-docs/` is intentionally opt-in. Open one narrow
file at a time for a specific API, PTX instruction, profiler metric, or tool
option.

## Source Attribution

This skill was split from `gpu-kernel-ako4all` so lightweight reference lookup
does not need to load the full AKO4ALL optimization workflow.

Bundled references include material derived from:

- Anthony Maio's Triton skills: <https://github.com/anthony-maio/triton-skills>
- cache-dit CUDA C++ kernel skill:
  <https://github.com/vipshop/cache-dit/tree/main/.copilot/skills/cuda-cpp-kernel>
- cache-dit CuTe DSL kernel skill:
  <https://github.com/vipshop/cache-dit/tree/main/.copilot/skills/cute-dsl-kernel>
- cache-dit CUTLASS C++ kernel skill:
  <https://github.com/vipshop/cache-dit/tree/main/.copilot/skills/cutlass-cpp-kernel>

See [references/source-attribution.md](references/source-attribution.md) for
details.
