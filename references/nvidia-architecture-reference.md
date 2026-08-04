# NVIDIA Architecture Reference

Based on the sm89, sm90, sm100, sm103, and sm120 optimization guides in the cache-dit kernel skills.

Read this file before interpreting `ncu`/`nsys` results or changing tile sizes, stage count, memory movement, tensor-core path, or occupancy assumptions.

## sm89: Ada Lovelace

Examples: L40S, RTX 4090, RTX 6000 Ada.

Key traits:

- 48 warps/SM, 1536 threads/SM, up to 24 blocks/SM
- 100 KB max shared memory per SM, 99 KB per thread block (128 KB unified L1 + shared data cache)
- large L2 on high-end devices, but GDDR bandwidth is far below HBM
- no TMA or thread-block clusters
- supports `cp.async`
- FP8 tensor cores exist, but custom kernels usually use FP16/BF16 with FP32 accumulation

Tuning bias:

- vectorize memory access aggressively
- rely on L2 reuse and fusion to compensate for lower memory bandwidth
- prefer 256 or 512 thread blocks; avoid 1024-thread blocks when occupancy matters
- use `cp.async` for suitable global-to-shared staging

## sm90: Hopper

Examples: H100, H200.

Key traits:

- 64 warps/SM, 2048 threads/SM, up to 32 blocks/SM
- 228 KB max shared memory per SM, 227 KB per thread block (256 KB unified L1 + shared data cache)
- shared-memory carveout sizes: 0, 8, 16, 32, 64, 100, 132, 164, 196, 228 KB
- HBM bandwidth and TMA support
- thread-block clusters and distributed shared memory
- WGMMA and warpgroup programming patterns

Tuning bias:

- use larger shared-memory tiles than Ada when they improve reuse
- inspect TMA overlap and warpgroup behavior
- use `nsys` for overlap and `ncu` for occupancy, register pressure, tensor-core utilization, and stall reasons

## sm100: Blackwell Datacenter

Examples: B200, GB200.

Key traits:

- 64 warps/SM, 2048 threads/SM, up to 32 blocks/SM
- 228 KB max shared memory per SM, 227 KB per thread block (256 KB unified L1 + shared data cache); same capacity as sm90
- very large L2 and HBM bandwidth
- enhanced TMA, multicast, clusters, and distributed shared memory
- tcgen05 tensor core instruction family
- TMEM separates tensor operands from the register file
- native FP4/FP6/FP8 paths

Tuning bias:

- consider larger tiles than Hopper only where TMEM frees registers; the shared-memory budget is identical to sm90 at 228 KB per SM
- use TMA for regular bulk movement
- use tcgen05/TMEM-capable library or DSL paths for GEMM-like kernels
- profile tensor-core utilization, TMA throughput, L2 hit rate, and cross-die effects

## sm103: Blackwell Ultra

Examples: B300, GB300.

Key traits:

- same SM microarchitecture as sm100: 64 warps/SM, 2048 threads/SM, up to 32 blocks/SM, 228 KB max shared memory per SM
- more SMs, larger L2, more HBM capacity, and PCIe Gen6
- sm100 kernels generally port directly

Tuning bias:

- query SM count at runtime and size grids for 160 SMs when applicable
- exploit larger L2 with persistence hints for hot inference data such as KV cache
- watch wave quantization: grid sizes just over a full wave can reduce average utilization

## sm120: Blackwell Desktop or Workstation

Examples: RTX 5090, RTX PRO 6000.

Key traits:

- closer to Ada than datacenter Blackwell for occupancy and execution model
- 48 warps/SM, 1536 threads/SM, up to 24 blocks/SM
- 100 KB max shared memory per SM, 99 KB per thread block (128 KB unified L1 + shared data cache)
- large L2 and GDDR7 bandwidth, but still far below B200 HBM
- supports TMA for regular bulk movement
- no clusters, no TMEM, no datacenter tcgen05 path
- tensor-core access is closer to WMMA/register-fragment style

Tuning bias:

- fuse kernels aggressively because memory bandwidth is the limiter
- watch register pressure because there is no TMEM to hold tensor operands
- shrink sm100 shared-memory tiles by at least 2.28x when porting (228 KB -> 100 KB per SM) and remove cluster assumptions
- prefer 256-thread blocks; avoid 1024-thread blocks when occupancy matters

## Cross-Architecture Rules

- Query SM count and device properties at runtime.
- Do not hardcode shared-memory budgets or SM counts; read `cudaDevAttrMaxSharedMemoryPerBlockOptin` instead.
- Shared memory above 48 KB per block requires dynamic shared memory plus an explicit `cudaFuncSetAttribute` opt-in on every architecture listed here.
- Authoritative capacity numbers live in `cuda-cpp/vendored-docs/cuda-guide/05-appendices/compute-capabilities.md`, Table 30 and Table 31. Prefer them over any per-stack optimization guide.
- Keep tile choices tied to target architecture.
- Validate on every architecture claimed by the code path.
- Treat performance conclusions as architecture-specific until measured elsewhere.
