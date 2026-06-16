# Source Attribution

This skill is a derivative, self-contained GPU programming reference bundle.
It was split from `gpu-kernel-ako4all` so reference lookup and learning tasks do
not need to load the AKO4ALL optimization workflow.

## Immediate Source

- Local source skill: `/home/stone/.claude/skills/gpu-kernel-ako4all`
- Copied into this skill: `references/`
- Excluded from this skill: `references/ako4all-kernel-loop.md`, `templates/`,
  and `scripts/ensure_ako4all_clean.sh`

## Upstream Sources Preserved From `gpu-kernel-ako4all`

1. **Triton skills by Anthony Maio**
   - Repository: <https://github.com/anthony-maio/triton-skills>
   - Copied into: `references/triton/`
   - Used for: Triton core patterns, launcher tiling, FlashAttention, fused
     epilogues, fused normalization, persistent matmul, quantized GEMM,
     memory-efficient patterns, and sequential stateful kernels.

2. **cache-dit CUDA C++ kernel skill**
   - Repository path: <https://github.com/vipshop/cache-dit/tree/main/.copilot/skills/cuda-cpp-kernel>
   - Copied into: `references/cuda-cpp/`
   - Includes the vendored documentation mirror under
     `references/cuda-cpp/vendored-docs/` for PTX ISA, CUDA Runtime/Driver,
     CUDA Programming Guide, Best Practices Guide, Nsight Compute, and Nsight
     Systems.
   - Used for: CUDA C++/PTX lookup, Runtime and Driver API reference routing,
     profiling/debugging references, performance traps, and architecture tuning.

3. **cache-dit CuTe DSL kernel skill**
   - Repository path: <https://github.com/vipshop/cache-dit/tree/main/.copilot/skills/cute-dsl-kernel>
   - Copied into: `references/cute-dsl/`
   - Used for: CuTe DSL workflow, API snapshots, decorators, runtime tensor
     conversion, pipeline abstractions, nvgpu cpasync, tcgen05, and validation
     guidance.

4. **cache-dit CUTLASS C++ kernel skill**
   - Repository path: <https://github.com/vipshop/cache-dit/tree/main/.copilot/skills/cutlass-cpp-kernel>
   - Copied into: `references/cutlass-cpp/`
   - Used for: CUTLASS/CuTe C++ source navigation, collective and epilogue
     workflow, rewrite validation, architecture-specific profiling, and kernel
     structure review.

## Restructuring Notes

- Upstream skill frontmatter was stripped before these files were copied, so
  bundled reference files are documents, not nested invocable skills.
- Shared architecture, troubleshooting, profiling, and template references are
  kept at top level under `references/`.
- Stack-specific `sm100`, `sm103`, and `sm120` guides remain under their stack
  directories because CUDA C++, CUTLASS/CuTe C++, and CuTe DSL advice differs.
- The CUDA / PTX / profiler documentation mirror is opt-in. Open one narrow file
  at a time for a specific API, PTX instruction, profiler metric, or tool option.
