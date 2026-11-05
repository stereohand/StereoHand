#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

// Integer-only fusion: factor gates, dynamic masks, target occupancy, counts.
// No floating point descriptor, projection, matching, or BA math is changed.
__global__ void coverage_kernel(
    const float* raw, const int64_t* source, const uint8_t* flags,
    const bool* stereo, const bool* source_motion, const bool* target_motion,
    int32_t* occupied, int64_t* counts, int n, int pixels, int width, int bits) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int selected = 0, unique = 0, target_index = -1;
  if (i < n) {
    float fx = raw[7*i+3], fy = raw[7*i+4];
    bool inside = fx >= 0 && fx < width && fy >= 0 && fy < pixels/width;
    int x = inside ? static_cast<int>(fx) : 0;
    int y = inside ? static_cast<int>(fy) : 0;
    int t = y * width + x;
    int64_t s = source[i];
    // Factor construction already guarantees finite integer in-frame targets.
    // Bounds checks protect callers with malformed indices.
    bool keep = inside &&
                s >= 0 && s < pixels && (flags[i] & bits) == bits && stereo[i];
    if (keep && !source_motion[s] && !target_motion[t]) {
      selected = 1;
      target_index = t;
    }
  }
  // Elect one lane for duplicate target pixels within each warp. This also
  // handles the degenerate all-to-one match without 32 contending atomics.
  unsigned peers = __match_any_sync(0xffffffff, target_index);
  if (selected && (threadIdx.x & 31) == __ffs(peers)-1)
    unique = atomicExch(occupied+target_index, 1) == 0;
  for (int offset = 16; offset; offset /= 2) {
    selected += __shfl_down_sync(0xffffffff, selected, offset);
    unique += __shfl_down_sync(0xffffffff, unique, offset);
  }
  __shared__ int source_sum[8], target_sum[8];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) {source_sum[warp] = selected; target_sum[warp] = unique;}
  __syncthreads();
  if (threadIdx.x == 0) {
    int a = 0, b = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {a += source_sum[k]; b += target_sum[k];}
    atomicAdd(reinterpret_cast<unsigned long long*>(counts), static_cast<unsigned long long>(a));
    atomicAdd(reinterpret_cast<unsigned long long*>(counts+1), static_cast<unsigned long long>(b));
  }
}

torch::Tensor coverage(
    torch::Tensor raw, torch::Tensor source, torch::Tensor flags,
    torch::Tensor stereo, torch::Tensor source_motion, torch::Tensor target_motion,
    int64_t width, int64_t bits) {
  TORCH_CHECK(raw.is_cuda() && raw.scalar_type() == torch::kFloat32 &&
              raw.dim() == 2 && raw.size(1) == 7 && raw.is_contiguous(), "raw must be contiguous CUDA [N,7] float32");
  auto device = raw.device();
  const c10::cuda::CUDAGuard guard(device);
  for (const auto& tensor : {source, flags, stereo, source_motion, target_motion}) {
    TORCH_CHECK(tensor.device() == device && tensor.is_contiguous() && tensor.dim() == 1,
                "coverage inputs must be contiguous vectors on the same device");
  }
  TORCH_CHECK(source.scalar_type() == torch::kInt64 && flags.scalar_type() == torch::kUInt8,
              "source must be int64 and flags uint8");
  TORCH_CHECK(stereo.scalar_type() == torch::kBool && source_motion.scalar_type() == torch::kBool &&
              target_motion.scalar_type() == torch::kBool, "gates and motion masks must be bool");
  TORCH_CHECK(source.numel() == raw.size(0) && flags.numel() == raw.size(0) &&
              stereo.numel() == raw.size(0), "factor lengths differ");
  int64_t pixels = source_motion.numel(), n = raw.size(0);
  TORCH_CHECK(pixels > 0 && pixels == target_motion.numel() && width > 0 && pixels % width == 0 &&
              pixels <= INT32_MAX && n <= INT32_MAX && bits >= 0 && bits <= 255, "invalid coverage dimensions or flags");
  auto counts = torch::zeros({2}, raw.options().dtype(torch::kInt64));
  if (n == 0) return counts;
  auto occupied = torch::zeros({pixels}, raw.options().dtype(torch::kInt32));
  coverage_kernel<<<(n+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
      raw.data_ptr<float>(), source.data_ptr<int64_t>(), flags.data_ptr<uint8_t>(),
      stereo.data_ptr<bool>(), source_motion.data_ptr<bool>(), target_motion.data_ptr<bool>(),
      occupied.data_ptr<int32_t>(), counts.data_ptr<int64_t>(), n, pixels, width, bits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return counts;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {m.def("coverage", &coverage);}
