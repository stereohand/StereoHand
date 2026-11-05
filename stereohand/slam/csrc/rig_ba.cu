#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

// One tile owns its output; deterministic second-stage reduction, no atomics.
constexpr int THREADS = 128;
constexpr int STATS = 46;  // upper(H8)=36, g8, robust cost, invalid count

__device__ void mv(const float* M, const float* x, float* y, bool transpose=false) {
  for (int r=0;r<3;r++) {
    y[r]=0;
    for (int c=0;c<3;c++) y[r]+=M[transpose?c*4+r:r*4+c]*x[c];
  }
}
__device__ double warp_sum(double v) {
  for(int o=16;o>0;o/=2) v+=__shfl_down_sync(0xffffffff,v,o);
  return v;
}
__device__ double block_sum(double v, double* shared) {
  int lane=threadIdx.x%32,warp=threadIdx.x/32;
  v=warp_sum(v);
  if(lane==0) shared[warp]=v;
  __syncthreads();
  v=threadIdx.x<THREADS/32?shared[lane]:0;
  if(warp==0) v=warp_sum(v);
  __syncthreads();
  return v;
}

template<bool NORMAL>
__global__ void tiles_kernel(const int64_t* pointers,const int64_t* counts,
 const int64_t* pairs,const int64_t* tiles,const float* T,const float* scale,
 const float* K,const float* E,double* partial,bool huber) {
  int tile=blockIdx.x,edge=tiles[tile*2];
  int64_t pixel=tiles[tile*2+1]+threadIdx.x;
  const int s=pairs[2*edge],t=pairs[2*edge+1];
  const float *Ti=T+16*(s/2),*Tj=T+16*(t/2),*Es=E+16*s,*Et=E+16*t,*Kt=K+9*t;
  const float* d=reinterpret_cast<const float*>(pointers[edge])+pixel*7;
  float r[3]={0,0,0}, J[3][8]={{0}}, rr[3]={0,0,0};
  double cost=0,bad=0;
  if(pixel<counts[edge]) {
    float q[3],a[3],world[3],y[3],z[3],v[3];
    for(int k=0;k<3;k++) {q[k]=d[k]*expf(scale[s]);v[k]=q[k]-Es[k*4+3];}
    mv(Es,v,a,true);mv(Ti,a,world);
    for(int k=0;k<3;k++){world[k]+=Ti[k*4+3];v[k]=world[k]-Tj[k*4+3];}
    mv(Tj,v,y,true);mv(Et,y,z);
    for(int k=0;k<3;k++)z[k]+=Et[k*4+3];
    float zz=fmaxf(z[2],1e-4f);
    r[0]=Kt[0]*z[0]/zz+Kt[2]-d[3];
    r[1]=Kt[4]*z[1]/zz+Kt[5]-d[4];
    r[2]=(logf(zz)-(d[5]+scale[t]))/10.f;
    bad=z[2]>.01f?0:1;
    for(int k=0;k<3;k++) {
      float absr=fabsf(r[k]);
      float c=huber?(absr<=1.345f?.5f*r[k]*r[k]:1.345f*(absr-.6725f)):.5f*r[k]*r[k];
      cost+=static_cast<double>(d[6]*c);
    }
    if(NORMAL) {
      float A[3][3],B[3][3]={{0}},ds[3];
      for(int row=0;row<3;row++)for(int col=0;col<3;col++) {
        A[row][col]=0;
        for(int k=0;k<3;k++)A[row][col]+=Et[row*4+k]*Tj[col*4+k];
      }
      B[0][0]=Kt[0]/zz;B[0][2]=-Kt[0]*z[0]/(zz*zz);
      B[1][1]=Kt[4]/zz;B[1][2]=-Kt[4]*z[1]/(zz*zz);B[2][2]=(1.f/zz)/10.f;
      mv(Es,q,a,true);mv(Ti,a,v);mv(Tj,v,y,true);mv(Et,y,ds);
      for(int row=0;row<3;row++) {
        float jp[6]={0};
        for(int col=0;col<3;col++)for(int k=0;k<3;k++)jp[col]+=B[row][k]*A[k][col];
        jp[3]=world[1]*jp[2]-world[2]*jp[1];
        jp[4]=world[2]*jp[0]-world[0]*jp[2];
        jp[5]=world[0]*jp[1]-world[1]*jp[0];
        float w=sqrtf(d[6]*(huber?fminf(1.f,1.345f/fmaxf(fabsf(r[row]),1e-12f)):1.f));
        for(int k=0;k<6;k++)J[row][k]=jp[k]*w;
        float js=0;for(int k=0;k<3;k++)js+=B[row][k]*ds[k];
        J[row][6]=js*w;J[row][7]=(row==2?-.1f:0.f)*w;rr[row]=r[row]*w;
      }
    }
  }
  __shared__ double shared[THREADS/32];
  if(NORMAL) {
    int stat=0;
    for(int a=0;a<8;a++)for(int b=a;b<8;b++) {
      double v=0;for(int row=0;row<3;row++)v+=double(J[row][a])*double(J[row][b]);
      double sum=block_sum(v,shared);if(threadIdx.x==0)partial[tile*STATS+stat]=sum;stat++;
    }
    for(int a=0;a<8;a++) {
      double v=0;for(int row=0;row<3;row++)v+=double(J[row][a])*double(rr[row]);
      double sum=block_sum(v,shared);if(threadIdx.x==0)partial[tile*STATS+36+a]=sum;
    }
  }
  double c=block_sum(cost,shared);if(threadIdx.x==0)partial[tile*(NORMAL?STATS:2)+(NORMAL?44:0)]=c;
  double b=block_sum(bad,shared);if(threadIdx.x==0)partial[tile*(NORMAL?STATS:2)+(NORMAL?45:1)]=b;
}

template<int WIDTH>
__global__ void reduce_kernel(const double* partial,const int64_t* offsets,double* output) {
  int edge=blockIdx.x,stat=blockIdx.y;
  double v=0;
  for(int64_t i=offsets[edge]+threadIdx.x;i<offsets[edge+1];i+=THREADS)v+=partial[i*WIDTH+stat];
  __shared__ double shared[THREADS/32];
  double sum=block_sum(v,shared);if(threadIdx.x==0)output[edge*WIDTH+stat]=sum;
}

torch::Tensor rig_stats(torch::Tensor pointers,torch::Tensor counts,torch::Tensor pairs,
 torch::Tensor tiles,torch::Tensor offsets,torch::Tensor T,torch::Tensor scale,
 torch::Tensor K,torch::Tensor E,bool normal,bool huber) {
  TORCH_CHECK(T.is_cuda() && T.scalar_type()==torch::kFloat32,"CUDA float32 poses required");
  c10::cuda::CUDAGuard guard(T.device());
  int nt=tiles.size(0),ne=pointers.size(0),width=normal?STATS:2;
  auto options=T.options().dtype(torch::kFloat64);
  auto partial=torch::empty({nt,width},options),output=torch::empty({ne,width},options);
  auto stream=at::cuda::getCurrentCUDAStream();
  if(normal) {
    tiles_kernel<true><<<nt,THREADS,0,stream>>>(pointers.data_ptr<int64_t>(),counts.data_ptr<int64_t>(),pairs.data_ptr<int64_t>(),tiles.data_ptr<int64_t>(),T.data_ptr<float>(),scale.data_ptr<float>(),K.data_ptr<float>(),E.data_ptr<float>(),partial.data_ptr<double>(),huber);
    reduce_kernel<STATS><<<dim3(ne,STATS),THREADS,0,stream>>>(partial.data_ptr<double>(),offsets.data_ptr<int64_t>(),output.data_ptr<double>());
  } else {
    tiles_kernel<false><<<nt,THREADS,0,stream>>>(pointers.data_ptr<int64_t>(),counts.data_ptr<int64_t>(),pairs.data_ptr<int64_t>(),tiles.data_ptr<int64_t>(),T.data_ptr<float>(),scale.data_ptr<float>(),K.data_ptr<float>(),E.data_ptr<float>(),partial.data_ptr<double>(),huber);
    reduce_kernel<2><<<dim3(ne,2),THREADS,0,stream>>>(partial.data_ptr<double>(),offsets.data_ptr<int64_t>(),output.data_ptr<double>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();return output;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("stats",&rig_stats);}
