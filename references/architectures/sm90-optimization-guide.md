# H100 (sm90) GPU Optimization Guide

Deep dive into H100-specific optimizations for CUDA kernels.

## Hopper Architecture Overview

### H100

| Spec          | Value     | Optimization Impact                   |
| ------------- | --------- | ------------------------------------- |
| SMs           | 132       | Grid sizing: aim for multiples of 132 |
| Threads/SM    | 2048      | 128-thread blocks: 16 fit before the thread limit binds |
| Warps/SM      | 64        | Occupancy denominator                 |
| Blocks/SM     | 32        | Hardware limit; 64-thread blocks hit it before the thread limit |
| Registers/SM  | 65536     | 32 per thread at full occupancy       |
| Shared Memory | 228 KB/SM | Max carveout; 227 KB per thread block |
| L2 Cache      | 50 MB     | Reuse across blocks                   |
| Memory BW     | 3.35 TB/s | Coalesced access critical             |
| Warp Size     | 32        | All reductions use warp shuffles      |

### H200

| Spec          | Value     | Optimization Impact                 |
| ------------- | --------- | ----------------------------------- |
| SMs           | 132       | Same GH100 die as H100              |
| Threads/SM    | 2048      | Same SM limits as H100              |
| Warps/SM      | 64        | Same as H100                        |
| Blocks/SM     | 32        | Same as H100                        |
| Registers/SM  | 65536     | Same as H100                        |
| Shared Memory | 228 KB/SM | Same SM architecture as H100        |
| L2 Cache      | 50 MB     | Same as H100                        |
| Memory BW     | 4.8 TB/s  | 43% more BW than H100 via HBM3e     |
| Warp Size     | 32        | All reductions use warp shuffles    |

### New Hopper Features

1. **Thread Block Clusters** - Groups of thread blocks co-scheduled on one GPC. Portable maximum is 8 blocks per cluster; query the device-specific maximum with `cudaOccupancyMaxPotentialClusterSize`. Small GPUs and MIG slices may allow fewer.
2. **Distributed Shared Memory** - Access shared memory across blocks in cluster. Total addressable is `blocks_per_cluster * smem_per_block`, but each SM still has only 228 KB.
3. **Tensor Memory Accelerator (TMA)** - Hardware-accelerated bulk async copy. Shared-memory destinations must be 16-byte aligned.
4. **WGMMA (`wgmma.mma_async`)** - Warpgroup-level async tensor-core MMA, the Hopper tensor-core path. A warpgroup is 4 contiguous warps (128 threads) whose first warp-rank is a multiple of 4. Matrix A may live in registers or shared memory; **matrix B must be in shared memory**; the accumulator D lives in **registers**. Requires the `sm_90a` target (see Compilation Flags).
5. **FP8 Support** - Native 8-bit floating point in tensor cores.
6. **Asynchronous Execution** - More overlap between compute and memory.

## Memory Hierarchy Optimization

### Global Memory Access Patterns

```cuda
// GOOD: Coalesced access (threads access consecutive addresses)
// Each thread reads 4 bytes, warp reads 128 bytes (one transaction)
int idx = blockIdx.x * blockDim.x + threadIdx.x;
float val = input[idx];

// BAD: Strided access (each thread in warp accesses different cache lines)
int idx = threadIdx.x * stride;  // Avoid stride > 1
float val = input[idx];
```

**Transaction sizes:**

- 32 bytes minimum
- 128 bytes optimal (full warp, FP32)
- Align to 128-byte boundaries when possible

### Vectorized Memory Access (Critical for Bandwidth)

Vectorized loads/stores dramatically improve memory bandwidth utilization:

**BFloat16 vectorization (2x elements per load):**

```cuda
// Load 2 bfloat16 elements at once (32-bit transaction)
const __nv_bfloat162* vec_input = reinterpret_cast<const __nv_bfloat162*>(row_input);

#pragma unroll 4
for (int i = tid; i < hidden_size / 2; i += stride) {
    __nv_bfloat162 v = vec_input[i];
    float v0 = __bfloat162float(v.x);
    float v1 = __bfloat162float(v.y);
    // Process v0, v1...
}

// Write back vectorized
__nv_bfloat162* vec_output = reinterpret_cast<__nv_bfloat162*>(row_output);
__nv_bfloat162 result;
result.x = __float2bfloat16(val0);
result.y = __float2bfloat16(val1);
vec_output[i] = result;
```

**FP16 vectorization:**

```cuda
const __half2* vec_input = reinterpret_cast<const __half2*>(row_input);
__half2 v = vec_input[i];
float v0 = __half2float(v.x);
float v1 = __half2float(v.y);
```

**FP32 vectorization (4x elements per load):**

```cuda
const float4* vec_input = reinterpret_cast<const float4*>(row_input);
float4 v = vec_input[i];
// v.x, v.y, v.z, v.w are 4 consecutive floats
```

**Benchmark Results (RMSNorm on H100):**

| Implementation                | Time (ms) |  Speedup  |
| :---------------------------- | :-------: | :-------: |
| Scalar loads                  |   0.065   |   1.00x   |
| Vectorized (\_\_nv_bfloat162) |   0.019   | **3.37x** |

**Bandwidth achieved:** 38% of H100's theoretical 3.35 TB/s

### L2 Cache Utilization

H100's 50MB L2 cache is significant:

```cuda
// For attention: Process Q blocks to maximize K,V cache reuse
// K,V tiles stay in L2 while Q block iterates

// Block size tuning for L2:
// BLOCK_SIZE_M = 128  (Q block)
// BLOCK_SIZE_N = 64   (K,V block)
// With head_dim=64, each tile = 128*64*2 = 16KB (FP16)
// Multiple tiles fit in L2 for reuse
```

### Shared Memory Configuration

H100 has a 256 KB unified data cache per SM, split between L1 and shared memory.
Valid shared-memory carveout sizes:

- 0, 8, 16, 32, 64, 100, 132, 164, 196, 228 KB
- L1 keeps the remainder and never drops below 28 KB, which is why 228 KB is the shared-memory ceiling
- A carveout percentage that does not land on a listed size is rounded up to the next one

Maximum shared memory for a single thread block is 227 KB; the driver reserves 1 KB.

For attention kernels with large tiles:

```cuda
// Query the opt-in limit instead of hardcoding it: H100 returns 232448 bytes (227 KB)
int max_optin = 0;
cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);

cudaFuncSetAttribute(
    attention_forward_kernel,
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    max_optin
);
```

### Bank Conflicts

Shared memory has 32 banks (4 bytes per bank):

```cuda
// Bank conflict example (all threads hit same bank)
__shared__ float data[1024];
float val = data[threadIdx.x * 32];  // BAD: 32-stride = same bank

// No bank conflict
float val = data[threadIdx.x];  // GOOD: consecutive access

// Padding helps only for column-major (transposed) access.
// Without padding, data[threadIdx.x][k] strides by 32 floats -> all 32 lanes hit one bank.
__shared__ float data[32][33];       // 33 instead of 32
float val = data[threadIdx.x][k];    // GOOD: stride 33 walks every bank

// Row-major access is already conflict-free and needs no padding:
// data[threadIdx.y][threadIdx.x] is 32 consecutive floats either way.
```

## Warp-Level Optimizations

### Shuffle Instructions

Fastest way to share data within a warp:

```cuda
// Reduction using shuffles (no shared memory needed)
template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// Broadcast from lane 0
float broadcast = __shfl_sync(0xffffffff, val, 0);

// Butterfly shuffle for max
float max_val = __shfl_xor_sync(0xffffffff, val, 16);
val = max(val, max_val);
// ... repeat for 8, 4, 2, 1
```

### Warp-Level Matrix Operations

For small matrices, keep data in registers:

```cuda
// Example: 4x4 matrix per warp (1 element per thread in first 16 lanes)
// More efficient than shared memory for small sizes
```

## Register Optimization

### Register Pressure

H100 allows 255 registers per thread. Monitor usage:

```bash
nvcc --ptxas-options=-v your_kernel.cu
# Shows: "Used X registers, Y bytes smem"
```

### Register Tiling

For attention, keep partial results in registers:

```cuda
// Each thread maintains its own row_max and row_sum
float row_max = -INFINITY;
float row_sum = 0.0f;

// And output accumulator (fits in registers if head_dim is small)
float out_acc[HEAD_DIM];  // Works for head_dim <= ~64
```

## Occupancy Tuning

### Calculating Occupancy

```
Occupancy = Active Warps per SM / Max Warps per SM (64)

Limiting factors (the smallest of these binds):
1. Registers: 65536 registers / (threads_per_block * regs_per_thread)
2. Shared Memory: 228KB / smem_per_block
3. Threads: 2048 / threads_per_block
4. Blocks: 32 blocks per SM (binds for blocks smaller than 64 threads)
```

### Block Size Selection

For H100 diffusers kernels:

| Kernel Type  | Threads/Block | Warps | Reasoning                              |
| ------------ | ------------- | ----- | -------------------------------------- |
| Element-wise | 256           | 8     | High occupancy, simple                 |
| Reduction    | 512-1024      | 16-32 | Need enough threads for full reduction |
| Attention    | 256           | 8     | Balance shared mem and registers       |

## Precision and Numerical Stability

### Online Softmax for Attention

Numerically stable softmax without materializing full attention matrix:

```cuda
// Traditional (bad for memory)
// scores = Q @ K^T  // [seq, seq] - huge!
// softmax(scores)
// output = scores @ V

// Online softmax (good)
float row_max = -INFINITY;
float row_sum = 0.0f;

for each K block:
    compute local_scores
    local_max = max(local_scores)

    // Update running statistics
    new_max = max(row_max, local_max)
    rescale = exp(row_max - new_max)

    row_sum = row_sum * rescale + sum(exp(local_scores - new_max))
    row_max = new_max

    // Update output accumulator with rescaling
    out_acc = out_acc * rescale + softmax_scores @ V_block
```

### Mixed Precision Pattern

Use FP32 for reductions, low precision for memory:

```cuda
// Input in FP16/BF16
float sum = 0.0f;  // Accumulate in FP32
for (int i = tid; i < hidden_size; i += blockDim.x) {
    float val = float(input[i]);  // Cast to FP32
    sum += val * val;
}
// Reduction in FP32
sum = block_reduce_sum(sum);

// Output in FP16/BF16
output[i] = scalar_t(result);  // Cast back
```

## Profiling and Debugging

### NVIDIA Nsight Systems (nsys)

System-wide profiling:

```bash
nsys profile -o profile_report python your_script.py

# Key metrics to watch:
# - Kernel duration
# - Memory transfer time
# - GPU idle time
# - Stream utilization
```

### NVIDIA Nsight Compute (ncu)

Detailed kernel analysis:

```bash
# Full metrics
ncu --set full -o metrics.ncu-rep python your_script.py

# Specific metrics
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed \
python your_script.py

# Key metrics for diffusers kernels:
# - Achieved occupancy
# - Memory throughput
# - Compute throughput
# - Warp stall reasons
```

### Common Performance Issues

1. **Low occupancy**: Too many registers or shared memory

   - Solution: Reduce register usage, use smaller block sizes

2. **Memory bound**: Low compute/memory ratio

   - Solution: Fuse operations, increase arithmetic intensity

3. **Bank conflicts**: Shared memory access pattern issues

   - Solution: Add padding, change access pattern

4. **Warp divergence**: Conditional branches within warp

   - Solution: Restructure to process similar elements together

5. **Launch overhead**: Too many small kernels
   - Solution: Fuse kernels, use CUDA graphs

## CUDA Compilation Flags

```bash
# For H100 specifically
nvcc -arch=sm_90 -O3 your_kernel.cu

# WGMMA, and any other architecture-specific feature, requires the "a" target:
nvcc -arch=sm_90a -O3 your_kernel.cu
# Note: sm_90a does NOT follow the onion-layer model. Code built for sm_90a
# cannot run on later generations (Blackwell etc.) and must be rebuilt.

# Useful flags:
# -maxrregcount=N    Limit registers per thread
# --ptxas-options=-v Print register/smem usage
# -lineinfo          Add debug line info
# --use_fast_math    Fast but less precise math
# -Xptxas -dlcm=ca   Cache global loads in L1
```

## Best Practices Summary

1. **Memory Access**: Always coalesce, align to 128 bytes
2. **Shared Memory**: Use for data reuse, watch bank conflicts
3. **Registers**: Prefer for small, thread-private data
4. **Reductions**: Use warp shuffles, avoid atomics when possible
5. **Precision**: BF16 for training, FP16 for inference, FP32 for accumulation
6. **Block Size**: Start with 256, tune based on occupancy
7. **Profile**: Use ncu to identify bottlenecks before optimizing
8. **Fuse**: Combine operations to reduce memory traffic
9. **Type Conversions**: Always use explicit `to_float()`/`from_float()` helpers (PyTorch disables implicit FP16/BF16 conversions)
