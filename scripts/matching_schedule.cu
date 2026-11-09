// Adapted from rmurai0610/MASt3R-SLAM, commit e6f4e3d474fad0e11f561482012be864ba8c3f17.
// CC BY-NC-SA 4.0; see ../stereohand/slam/csrc/mast3r_LICENSE.md. Adapted to original StereoHand dense radius-12 search strategy.
#include <torch/extension.h>
#include <cmath>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>


#include <ATen/ATen.h>
#include <ATen/NativeFunctions.h>
#include <ATen/Parallel.h>

#include <cuda/std/limits>

#define BLOCK 16

__forceinline__ __device__ bool inside_image(int u, int v, int W, int H) {
  return v >= 0 && v < H && u >= 0 && u < W;
}

__forceinline__ __device__ void clamp(float& x, const float min, const float max) {
  x = fmin(fmax(x, min), max);
}

template <typename scalar_t>
__global__ void refine_matches_kernel(
    const torch::PackedTensorAccessor32<scalar_t,4,torch::RestrictPtrTraits> D11,
    const torch::PackedTensorAccessor32<scalar_t,3,torch::RestrictPtrTraits> D21,
    const torch::PackedTensorAccessor32<long,3,torch::RestrictPtrTraits> p1,
    torch::PackedTensorAccessor32<long,3,torch::RestrictPtrTraits> p1_new,
    const int radius,
    const int dilation_max
    )
{
  // batch index
  const uint64_t n = blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t b = blockIdx.y;
  if (n >= p1.size(1)) return; // Sparse query count need not be divisible by BLOCK.

  const int h = D11.size(1);
  const int w = D11.size(2);
  const int fdim = D11.size(3);

  // Get pixel and its features
  long u0 = p1[b][n][0];
  long v0 = p1[b][n][1];

  scalar_t max_score = -INFINITY;
  long u_new = u0 - radius;
  long v_new = v0 - radius;

  for (int d=dilation_max; d>0; d--) {
    const int rd = radius*d;
    const int diam = 2*rd + 1;
    for (int i=0; i<diam; i+=d) {
      for (int j=0; j<diam; j+=d) {
        const long u = u0 - rd + j;
        const long v = v0 - rd + i;

        if (inside_image(u, v, w, h)) {
          scalar_t score = 0.0;
          for (int k=0; k<fdim; k++) {
            score += D21[b][n][k] * D11[b][v][u][k];
          }

          if (score > max_score) {
            max_score = score;
            u_new = u;
            v_new = v;
          }

        }
      }
    }
    // Update where search is centered from previous update
    u0 = u_new;
    v0 = v_new;
  }

  p1_new[b][n][0] = u_new;
  p1_new[b][n][1] = v_new;
}


std::vector<torch::Tensor> refine_matches_cuda(
    torch::Tensor D11,
    torch::Tensor D21,
    torch::Tensor p1,
    const int radius,
    const int dilation, const int threads_per_block)
{
  TORCH_CHECK(D11.is_cuda() && D21.is_cuda() && p1.is_cuda(), "CUDA inputs required");
  const c10::cuda::CUDAGuard guard(D11.device());
  TORCH_CHECK(D21.device()==D11.device() && p1.device()==D11.device(), "same device required");
  TORCH_CHECK(D11.dim()==4 && D21.dim()==3 && p1.dim()==3 && p1.size(2)==2, "invalid shapes");
  TORCH_CHECK(D11.is_contiguous() && D21.is_contiguous() && p1.is_contiguous(), "contiguous inputs required");
  TORCH_CHECK(D11.scalar_type()==D21.scalar_type() && p1.scalar_type()==torch::kInt64, "invalid dtypes");
  TORCH_CHECK(D11.size(0)==D21.size(0) && D21.size(0)==p1.size(0) &&
              D21.size(1)==p1.size(1) && D11.size(3)==D21.size(2), "shape mismatch");
  TORCH_CHECK(((radius>=0 && radius<=4) || radius==8 || radius==12) && (dilation==1 || dilation==2), "unsupported ablation schedule");
  TORCH_CHECK(threads_per_block==16 || threads_per_block==128, "block must be 16 or 128");
  const auto batch_size = p1.size(0);
  const auto n = p1.size(1);

  const dim3 blocks((n + threads_per_block - 1) / threads_per_block,
                    batch_size);

  const dim3 threads(threads_per_block);

  auto opts = p1.options();
  torch::Tensor p1_new = torch::zeros(
    {batch_size, n, 2}, opts);

  if (n == 0) return {p1_new};
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(D11.scalar_type(), "refine_matches_kernel", ([&] {
    refine_matches_kernel<scalar_t><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      D11.packed_accessor32<scalar_t,4,torch::RestrictPtrTraits>(),
      D21.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>(),
      p1.packed_accessor32<long,3,torch::RestrictPtrTraits>(),
      p1_new.packed_accessor32<long,3,torch::RestrictPtrTraits>(),
      radius,
      dilation
    );
   }));

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {p1_new};

}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {m.def("refine_matches", &refine_matches_cuda);}
