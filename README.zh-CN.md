# GPU Program Reference

这是一个自包含的 GPU 编程参考 skill，覆盖 CUDA C++、PTX、NVIDIA GPU
架构、Triton、CUTLASS/CuTe、CuTe DSL，以及 NVIDIA profiling/debugging 工具。

这个仓库适合做参考查询和学习型回答。如果任务是完整的 kernel 优化循环，需要
baseline、profiling、迭代日志和 benchmark 证据，请使用 `gpu-kernel-ako4all`。

English documentation: [README.md](README.md)

## 覆盖范围

- CUDA C++ 编程模型、Runtime API、Driver API、stream、event、graph、
  memory hierarchy，以及构建和调试基础。
- PTX 语法、指令语义、特殊寄存器、memory consistency、inline PTX 查询。
- `sm89`、`sm90`、`sm100`、`sm103`、`sm120` 的 NVIDIA 架构笔记。
- Triton kernel 编程模式和教学示例。
- CUTLASS/CuTe C++ 与 CuTe DSL 的参考导航。
- Nsight Compute、Nsight Systems、compute-sanitizer、cuda-gdb、cuobjdump、
  NVTX 等工具参考。

## 仓库结构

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

`SKILL.md` 是入口文件。它会先把问题路由到紧凑参考文件，再按需进入更窄的
bundled 文档。

## 安装

把仓库 clone 或复制到 skills 目录：

```bash
git clone git@github.com:Stone749990226/gpu-program-reference.git \
  ~/.claude/skills/gpu-program-reference
```

如果目录已经存在，可以这样更新：

```bash
cd ~/.claude/skills/gpu-program-reference
git pull
```

## 使用方式

向 agent 明确要求使用 `gpu-program-reference` 回答 GPU 编程参考问题，例如：

- "Use gpu-program-reference to explain CUDA stream ordering."
- "Use gpu-program-reference to look up PTX `cp.async` semantics."
- "Use gpu-program-reference to compare Nsight Compute occupancy metrics."
- "Use gpu-program-reference for a minimal Triton masked load example."

回答时，这个 skill 应该：

- 优先使用 bundled references，而不是凭记忆回答。
- 先窄范围搜索，再打开大型 vendored documentation。
- 说明使用了哪些参考文件。
- 区分文档事实和工程推断。
- 除非用户明确要求生产代码，否则示例保持短小、教学导向。

## 参考路由

先从这些紧凑文件开始，再进入更大的文档：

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
- Profiling 和 debugging:
  `references/profiling-debugging-reference.md`
- 架构:
  `references/nvidia-architecture-reference.md`
- Troubleshooting:
  `references/troubleshooting.md`

`references/cuda-cpp/vendored-docs/` 下的 CUDA / PTX / profiler 文档镜像是按需使用的。
针对具体 API、PTX 指令、profiler metric 或工具选项时，只打开一个窄范围文件。

## 来源归属

这个 skill 从 `gpu-kernel-ako4all` 拆分出来，目的是让轻量参考查询不需要加载完整的
AKO4ALL 优化工作流。

Bundled references 包含以下来源的衍生内容：

- Anthony Maio 的 Triton skills: <https://github.com/anthony-maio/triton-skills>
- cache-dit CUDA C++ kernel skill:
  <https://github.com/vipshop/cache-dit/tree/main/.copilot/skills/cuda-cpp-kernel>
- cache-dit CuTe DSL kernel skill:
  <https://github.com/vipshop/cache-dit/tree/main/.copilot/skills/cute-dsl-kernel>
- cache-dit CUTLASS C++ kernel skill:
  <https://github.com/vipshop/cache-dit/tree/main/.copilot/skills/cutlass-cpp-kernel>

详细信息见 [references/source-attribution.md](references/source-attribution.md)。
