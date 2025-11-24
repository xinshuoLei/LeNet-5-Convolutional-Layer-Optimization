#include <cmath>
#include <iostream>
#include <cuda_fp16.h>
#include "gpu-new-forward.h"

#define TILE_WIDTH 18
#define TILE_WIDTH_LAYER2 8
#define ATOMIC_TILE_WIDTH 14
#define MUL_TILE_WIDTH 16
#define UNROLL_TILE_WIDTH 512

__constant__ float constant_mask[13000];


#define memCheck()                                                                          \
    if(cudaGetLastError() != cudaSuccess)                                                   \
    {                                                                                       \
        std::cout<<"CUDA error: "<<cudaGetErrorString(cudaGetLastError())<<std::endl;       \
        exit(-1);                                                                           \
    }

__global__ void conv_forward_kernel(float *output, const float *input, const float *mask, const int B, const int M, const int C, const int H, const int W, const int K,const int S)
{
    /*
    Modify this function to implement the forward pass described in Chapter 16.
    We have added an additional dimension to the tensors to support an entire mini-batch
    The goal here is to be correct AND fast.

    Function paramter definitions:
    output - output
    input - input
    mask - convolution kernel
    B - batch_size (number of images in x)
    M - number of output feature maps
    C - number of input feature maps
    H - input height dimension
    W - input width dimension
    K - kernel height and width (K x K)
    S - stride step length
    */

    const int H_out = (H - K)/S + 1;
    const int W_out = (W - K)/S + 1;
    // (void)H_out; // silence declared but never referenced warning. remove this line when you start working
    // (void)W_out; // silence declared but never referenced warning. remove this line when you start working

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)
    // out_4d(0,0,0,0) = a

    #define out_4d(i3, i2, i1, i0) output[(i3) * (M * H_out * W_out) + (i2) * (H_out * W_out) + (i1) * (W_out) + i0]
    #define in_4d(i3, i2, i1, i0) input[(i3) * (C * H * W) + (i2) * (H * W) + (i1) * (W) + i0]
    #define mask_4d(i3, i2, i1, i0) mask[(i3) * (C * K * K) + (i2) * (K * K) + (i1) * (K) + i0]

    // Insert your GPU convolution kernel code here
    int W_grid = ceil(1.0 * W_out / TILE_WIDTH);
    int m = blockIdx.x;
    int b = blockIdx.z;
    int h = (blockIdx.y / W_grid) * TILE_WIDTH + threadIdx.y;
    int w = (blockIdx.y % W_grid) * TILE_WIDTH + threadIdx.x;
    
    float res = 0.0f;

    if (h < H_out && w < W_out) {
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < K; p++) {
                for (int q = 0; q < K; q++) {
                    res += in_4d(b, c, h * S + p, w * S + q) * mask_4d(m, c, p, q);
                }
            }
        }
        out_4d(b, m, h, w) = res;
    }

    #undef out_4d
    #undef in_4d
    #undef mask_4d
}

__global__ void conv_forward_kernel_constant_mem(float *output, const float * input, const int B, const int M, const int C, const int H, const int W, const int K,const int S,const int H_out,const int W_out,const int W_grid)
{
    /*
    Modify this function to implement the forward pass described in Chapter 16.
    We have added an additional dimension to the tensors to support an entire mini-batch
    The goal here is to be correct AND fast.

    Function paramter definitions:
    output - output
    input - input
    mask - convolution kernel
    B - batch_size (number of images in x)
    M - number of output feature maps
    C - number of input feature maps
    H - input height dimension
    W - input width dimension
    K - kernel height and width (K x K)
    S - stride step length
    */

    // (void)H_out; // silence declared but never referenced warning. remove this line when you start working
    // (void)W_out; // silence declared but never referenced warning. remove this line when you start working

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)
    // out_4d(0,0,0,0) = a

    #define out_4d(i3, i2, i1, i0) output[(i3) * (M * H_out * W_out) + (i2) * (H_out * W_out) + (i1) * (W_out) + i0]
    #define in_4d(i3, i2, i1, i0) input[(i3) * (C * H * W) + (i2) * (H * W) + (i1) * (W) + i0]
    #define mask_4d(i3, i2, i1, i0) constant_mask[(i3) * (C * K * K) + (i2) * (K * K) + (i1) * (K) + i0]

    // Insert your GPU convolution kernel code here
    int m = blockIdx.x;
    int b = blockIdx.z;
    int h = (blockIdx.y / W_grid) * TILE_WIDTH + threadIdx.y;
    int w = (blockIdx.y % W_grid) * TILE_WIDTH + threadIdx.x;
    
    float res = 0.0f;

    if (h < H_out && w < W_out) {
        #pragma unroll 2
        for (int c = 0; c < C; c++) {
            #pragma unroll 5
            for (int p = 0; p < K; p++) {
                #pragma unroll 3
                for (int q = 0; q < K; q++) {
                    res += in_4d(b, c, h * S + p, w * S + q) * mask_4d(m, c, p, q);
                }
            }
        }
        out_4d(b, m, h, w) = res;
    }

    #undef out_4d
    #undef in_4d
    #undef mask_4d
}

__global__ void conv_forward_kernel_constant_mem2(float *output, const float*  __restrict__ input, const int B, const int M, const int C, const int H, const int W, const int K,const int S,const int H_out, const int W_out,const int W_grid)
{
    /*
    Modify this function to implement the forward pass described in Chapter 16.
    We have added an additional dimension to the tensors to support an entire mini-batch
    The goal here is to be correct AND fast.

    Function paramter definitions:
    output - output
    input - input
    mask - convolution kernel
    B - batch_size (number of images in x)
    M - number of output feature maps
    C - number of input feature maps
    H - input height dimension
    W - input width dimension
    K - kernel height and width (K x K)
    S - stride step length
    */

    // (void)H_out; // silence declared but never referenced warning. remove this line when you start working
    // (void)W_out; // silence declared but never referenced warning. remove this line when you start working

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)
    // out_4d(0,0,0,0) = a

    #define out_4d(i3, i2, i1, i0) output[(i3) * (M * H_out * W_out) + (i2) * (H_out * W_out) + (i1) * (W_out) + i0]
    #define in_4d(i3, i2, i1, i0) input[(i3) * (C * H * W) + (i2) * (H * W) + (i1) * (W) + i0]
    #define mask_4d(i3, i2, i1, i0) constant_mask[(i3) * (C * K * K) + (i2) * (K * K) + (i1) * (K) + i0]

    // Insert your GPU convolution kernel code here
    int m = blockIdx.x;
    int b = blockIdx.z;
    int h = (blockIdx.y / W_grid) * TILE_WIDTH_LAYER2 + threadIdx.y;
    int w = (blockIdx.y % W_grid) * TILE_WIDTH_LAYER2 + threadIdx.x;
    
    float res = 0.0f;

    if (h < H_out && w < W_out) {
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < K; p++) {
                for (int q = 0; q < K; q++) {
                    res += in_4d(b, c, h * S + p, w * S + q) * mask_4d(m, c, p, q);
                }
            }
        }
        out_4d(b, m, h, w) = res;
    }

    #undef out_4d
    #undef in_4d
    #undef mask_4d
}

__global__ void conv_forward_kernel_atomicAdd(float *output, const float *input, const float *mask, const int B, const int M, const int C, const int H, const int W, const int K,const int S)
{
    /*
    kenrl for optimization "Input channel reduction: atomics"

    Modify this function to implement the forward pass described in Chapter 16.
    We have added an additional dimension to the tensors to support an entire mini-batch
    The goal here is to be correct AND fast.

    Function paramter definitions:
    output - output
    input - input
    mask - convolution kernel
    B - batch_size (number of images in x)
    M - number of output feature maps
    C - number of input feature maps
    H - input height dimension
    W - input width dimension
    K - kernel height and width (K x K)
    S - stride step length
    */

    const int H_out = (H - K)/S + 1;
    const int W_out = (W - K)/S + 1;
    // (void)H_out; // silence declared but never referenced warning. remove this line when you start working
    // (void)W_out; // silence declared but never referenced warning. remove this line when you start working

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)
    // out_4d(0,0,0,0) = a

    #define out_4d(i3, i2, i1, i0) output[(i3) * (M * H_out * W_out) + (i2) * (H_out * W_out) + (i1) * (W_out) + i0]
    #define in_4d(i3, i2, i1, i0) input[(i3) * (C * H * W) + (i2) * (H * W) + (i1) * (W) + i0]
    #define mask_4d(i3, i2, i1, i0) mask[(i3) * (C * K * K) + (i2) * (K * K) + (i1) * (K) + i0]

    // Insert your GPU convolution kernel code here
    int W_grid = ceil(1.0 * W_out / ATOMIC_TILE_WIDTH);
    int m = blockIdx.x;
    int b = blockIdx.z;
    int h = (blockIdx.y / W_grid) * ATOMIC_TILE_WIDTH + threadIdx.y;
    int w = (blockIdx.y % W_grid) * ATOMIC_TILE_WIDTH + threadIdx.x;
    int c = threadIdx.z;
    
    float res = 0.0f;

    if (h < H_out && w < W_out) {
        for (int p = 0; p < K; p++) {
            for (int q = 0; q < K; q++) {
                res += in_4d(b, c, h * S + p, w * S + q) * mask_4d(m, c, p, q);
            }
        }
        atomicAdd(&out_4d(b, m, h, w), res);
    }

    #undef out_4d
    #undef in_4d
    #undef mask_4d
}

__global__ void conv_forward_kernel_fp16(float *output, half *input, const float *mask, const int B, const int M, const int C, const int H, const int W, const int K,const int S)
{
    /*
    kernel for optimization "FP16 arithmetic"

    Modify this function to implement the forward pass described in Chapter 16.
    We have added an additional dimension to the tensors to support an entire mini-batch
    The goal here is to be correct AND fast.

    Function paramter definitions:
    output - output
    input - input
    mask - convolution kernel
    B - batch_size (number of images in x)
    M - number of output feature maps
    C - number of input feature maps
    H - input height dimension
    W - input width dimension
    K - kernel height and width (K x K)
    S - stride step length
    */

    const int H_out = (H - K)/S + 1;
    const int W_out = (W - K)/S + 1;
    // (void)H_out; // silence declared but never referenced warning. remove this line when you start working
    // (void)W_out; // silence declared but never referenced warning. remove this line when you start working

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)
    // out_4d(0,0,0,0) = a

    #define out_4d(i3, i2, i1, i0) output[(i3) * (M * H_out * W_out) + (i2) * (H_out * W_out) + (i1) * (W_out) + i0]
    #define in_4d(i3, i2, i1, i0) input[(i3) * (C * H * W) + (i2) * (H * W) + (i1) * (W) + i0]
    #define mask_4d(i3, i2, i1, i0) mask[(i3) * (C * K * K) + (i2) * (K * K) + (i1) * (K) + i0]

    // Insert your GPU convolution kernel code here
    int W_grid = ceil(1.0 * W_out / TILE_WIDTH);
    int m = blockIdx.x;
    int b = blockIdx.z;
    int h = (blockIdx.y / W_grid) * TILE_WIDTH + threadIdx.y;
    int w = (blockIdx.y % W_grid) * TILE_WIDTH + threadIdx.x;
    
    half res = __float2half(0.0f);

    if (h < H_out && w < W_out) {
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < K; p++) {
                for (int q = 0; q < K; q++) {
                    res = __hfma(in_4d(b, c, h * S + p, w * S + q), __float2half(mask_4d(m, c, p, q)), res);
                }
            }
        }
        out_4d(b, m, h, w) = __half2float(res);
    }

    #undef out_4d
    #undef in_4d
    #undef mask_4d
}

__global__ void input_fp16_conversion(half *output, const float *input,  const int C, const int H, const int W)
{


    #define out_4d(i3, i2, i1, i0) output[(i3) * (C * H * W) + (i2) * (H * W) + (i1) * (W) + i0]
    #define in_4d(i3, i2, i1, i0) input[(i3) * (C * H * W) + (i2) * (H * W) + (i1) * (W) + i0]
    #define mask_4d(i3, i2, i1, i0) mask[(i3) * (C * K * K) + (i2) * (K * K) + (i1) * (K) + i0]

    // Insert your GPU convolution kernel code here
    int c = blockIdx.x;
    int b = blockIdx.z;
    int W_grid = ceil(1.0 * W / TILE_WIDTH);
    int h = (blockIdx.y / W_grid) * TILE_WIDTH + threadIdx.y;
    int w = (blockIdx.y % W_grid) * TILE_WIDTH + threadIdx.x;
    
    half res = 0.0f;

    if (h < H && w < W) {
        out_4d(b, c, h, w) = __float2half(in_4d(b, c, h, w));
    }

    #undef out_4d
    #undef in_4d
    #undef mask_4d
}



__global__ void conv_forward_kernel_tiled(float *output, const float *input, const float *mask, const int B, const int M, const int C, const int H, const int W, const int K,const int S)
{
    /*
    kernel for "Tiled shared memory convolution"

    Modify this function to implement the forward pass described in Chapter 16.
    We have added an additional dimension to the tensors to support an entire mini-batch
    The goal here is to be correct AND fast.

    Function paramter definitions:
    output - output
    input - input
    mask - convolution kernel
    B - batch_size (number of images in x)
    M - number of output feature maps
    C - number of input feature maps
    H - input height dimension
    W - input width dimension
    K - kernel height and width (K x K)
    S - stride step length
    */

    const int H_out = (H - K)/S + 1;
    const int W_out = (W - K)/S + 1;
    // (void)H_out; // silence declared but never referenced warning. remove this line when you start working
    // (void)W_out; // silence declared but never referenced warning. remove this line when you start working

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)
    // out_4d(0,0,0,0) = a

    #define out_4d(i3, i2, i1, i0) output[(i3) * (M * H_out * W_out) + (i2) * (H_out * W_out) + (i1) * (W_out) + i0]
    #define in_4d(i3, i2, i1, i0) input[(i3) * (C * H * W) + (i2) * (H * W) + (i1) * (W) + i0]
    #define mask_4d(i3, i2, i1, i0) mask[(i3) * (C * K * K) + (i2) * (K * K) + (i1) * (K) + i0]

    int SHARED_MEM_WIDTH = ((TILE_WIDTH - 1) * S + K);
    extern __shared__ float tile[];
    #define tile_2d(i1, i0) tile[(i1) * (SHARED_MEM_WIDTH) + i0]

    // Insert your GPU convolution kernel code here
    int W_grid = ceil(1.0 * W_out / TILE_WIDTH);
    int m = blockIdx.x;
    int b = blockIdx.z;
    int h_base = (blockIdx.y / W_grid) * TILE_WIDTH;
    int w_base = (blockIdx.y % W_grid) * TILE_WIDTH;
    int h0 = threadIdx.x;
    int w0 = threadIdx.y;
    int h = h_base + h0;
    int w = w_base + w0;

    int h_base_s = h_base * S;
    int w_base_s = w_base * S;
    int h_s = h_base_s + h0;
    int w_s = w_base_s + w0; 
    
    float res = 0.0f;

    for (int c = 0; c < C; c++) {
        for (int i = h_s; i < h_base_s + SHARED_MEM_WIDTH; i += TILE_WIDTH) {
            for (int j = w_s; j < w_base_s + SHARED_MEM_WIDTH; j += TILE_WIDTH) {
                if (i - h_base_s < SHARED_MEM_WIDTH && j - w_base_s < SHARED_MEM_WIDTH) {
                    if (i < H && j < W) {
                        tile_2d(i - h_base_s, j - w_base_s) = in_4d(b, c, i, j);
                    } else {
                        tile_2d(i - h_base_s, j - w_base_s) = 0.0f;
                    }
                }
            }
        }
        __syncthreads();
        for (unsigned int p = 0; p < K; p++) {
            for (unsigned int q = 0; q < K; q++) {
                if ((h - h_base) * S + p < SHARED_MEM_WIDTH && (w - w_base) * S + q < SHARED_MEM_WIDTH) {
                    res += tile_2d((h - h_base) * S + p, (w - w_base) * S + q) * mask_4d(m, c, p, q);
                }
            }
        }
        __syncthreads();
    }

    if (h < H_out && w < W_out) {
        out_4d(b, m, h, w) = res;
    }

    #undef out_4d
    #undef in_4d
    #undef mask_4d
}

__global__ void matrix_multiply_shared(const float *A, float *B, float *C,
                                     int numARows, int numAColumns,
                                     int numBRows, int numBColumns,
                                     int numCRows, int numCColumns) {
  //@@ Insert code to implement matrix multiplication here
  //@@ You have to use shared memory for this MP
  __shared__ float subTileA[MUL_TILE_WIDTH][MUL_TILE_WIDTH];
  __shared__ float subTileB[MUL_TILE_WIDTH][MUL_TILE_WIDTH];
  int bx = blockIdx.x; 
  int by = blockIdx.y;
  int tx = threadIdx.x; 
  int ty = threadIdx.y;
  int batch = blockIdx.z;
  
  int Row = by * MUL_TILE_WIDTH + ty;
  int Col = bx * MUL_TILE_WIDTH + tx;
  float Cvalue = 0;

  for (int q = 0; q < ceil((1.0 * numAColumns) / MUL_TILE_WIDTH); ++q) {
    // Collaborative loading of M and N tiles into shared memory
    if ((Row < numCRows) && (q * MUL_TILE_WIDTH + tx < numAColumns)) {
      subTileA[ty][tx] = A[Row * numAColumns + q * MUL_TILE_WIDTH + tx];
    } else {
      subTileA[ty][tx] = 0;
    }
    if ((Col < numCColumns) && (q * MUL_TILE_WIDTH + ty < numBRows)) {
      subTileB[ty][tx] = B[batch * (numBColumns * numBRows) + (q * MUL_TILE_WIDTH + ty) * numBColumns + Col];
    } else {
      subTileB[ty][tx] = 0;
    }
    __syncthreads();
    for (int k = 0; k < MUL_TILE_WIDTH; ++k) {
      Cvalue += subTileA[ty][k] * subTileB[k][tx];
    }
    __syncthreads();
  }

  if ((Row < numCRows) && (Col < numCColumns)) {
    C[batch * (numCColumns * numCRows) + Row * numCColumns + Col] = Cvalue;
  }
}

__global__ void input_unroll_kernel(float *output, const float *input, const int B, const int C, const int H, const int W, const int K, const int S) {
    const int H_out = (H - K)/S + 1;
    const int W_out = (W - K)/S + 1;
    const int W_unroll = H_out * W_out;
    const int H_unroll = C * K * K;

    #define out_3d(i2, i1, i0) output[(i2) * (H_unroll * W_unroll) + (i1) * (W_unroll) + i0]
    #define in_4d(i3, i2, i1, i0) input[(i3) * (C * H * W) + (i2) * (H * W) + (i1) * (W) + i0]
    
    unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int b = blockIdx.y;
    if (t < C * W_unroll) {
        int c = t / W_unroll;
        int w = (t % W_unroll) % W_out;
        int h = (t % W_unroll) / W_out;

        int w_unroll = h * W_out + w;
        int w_base = c * K * K;
        for (unsigned int p = 0; p < K; p++) {
            for (unsigned int q = 0; q < K; q++) {
                unsigned int h_unroll = w_base + p * K + q;
                out_3d(b, h_unroll, w_unroll) = in_4d(b, c, h * S + p, w  * S + q);
            }
        }
    }
    #undef out_3d
    #undef in_4d
}


	
__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int B, const int M, const int C, const int H, const int W, const int K, const int S)
{
    // Allocate memory and copy over the relevant data structures to the GPU

    // We pass double pointers for you to initialize the relevant device pointers,
    //  which are passed to the other two functions.

    // Useful snippet for error checking
    // cudaError_t error = cudaGetLastError();
    // if(error != cudaSuccess)
    // {
    //     std::cout<<"CUDA error: "<<cudaGetErrorString(error)<<std::endl;
    //     exit(-1);
    // }

    const int H_out = (H - K)/S + 1;
    const int W_out = (W - K)/S + 1;

    cudaMalloc((void **) device_input_ptr, (B * C * H * W) * sizeof(float));
    // memCheck();
    cudaMalloc((void **) device_output_ptr, (B * M * H_out * W_out) * sizeof(float));
    // memCheck();
    cudaMalloc((void **) device_mask_ptr, (M * C * K * K) * sizeof(float));
    // memCheck();
    cudaMemcpy(*device_input_ptr, host_input, (B * C * H * W) * sizeof(float), cudaMemcpyHostToDevice);
    // memCheck();
    // cudaMemcpy(*device_mask_ptr, host_mask, (M * C * K * K) * sizeof(float), cudaMemcpyHostToDevice);
    // memCheck();
    cudaMemcpyToSymbol(constant_mask, host_mask, sizeof(float) * M * C * K * K, 0);
   
}


__host__ void GPUInterface::conv_forward_gpu(float *device_output, const float * __restrict__ device_input, const float *device_mask, const int B, const int M, const int C, const int H, const int W, const int K, const int S)
{
    // Set the kernel dimensions and call the kernel
    const int H_out = (H - K)/S + 1;
    const int W_out = (W - K)/S + 1;

    const int W_grid = ceil(1.0 * W_out / TILE_WIDTH);
    const int H_grid = ceil(1.0 * H_out / TILE_WIDTH);
    int Y = H_grid * W_grid;

    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH, 1);
    dim3 dimGrid(M, Y, B);

    const int W_grid2 = ceil(1.0 * W_out / TILE_WIDTH_LAYER2);
    const int H_grid2 = ceil(1.0 * H_out / TILE_WIDTH_LAYER2);
    int Y2 = H_grid2 * W_grid2;

    dim3 dimBlock2(TILE_WIDTH_LAYER2, TILE_WIDTH_LAYER2, 1);
    dim3 dimGrid2(M, Y2, B);

    // --------- start of baseline + tile size sweeping ----------
    if (C == 1) {
        // layer 1
        conv_forward_kernel_constant_mem2<<<dimGrid2, dimBlock2>>>(device_output, device_input, B, M, C, H, W, K, S, H_out, W_out, W_grid2);
    } else {
        // layer 2
        conv_forward_kernel_constant_mem<<<dimGrid, dimBlock>>>(device_output, device_input, B, M, C, H, W, K, S, H_out, W_out, W_grid);
    }

    // --------- end of baseline + tile size sweeping -------------

    // --------- start of "Tiled shared memory convolution" ---------
    // size_t shmem_size = sizeof(float) * ((TILE_WIDTH - 1) * S + K) * ((TILE_WIDTH - 1) * S + K);
    // conv_forward_kernel_tiled<<<dimGrid, dimBlock, shmem_size>>>(device_output, device_input, device_mask, B, M, C, H, W, K, S);
    // --------- end of "Tiled shared memory convolution" -----------

    // --------- start of "FP 16 arithmetic" ---------
    // half *input_fp16;
    // cudaMalloc((void **) &input_fp16, (B * C * H * W) * sizeof(half));
    // int Y_fp16 = ceil(1.0 * W / TILE_WIDTH) * ceil(1.0 * H / TILE_WIDTH);
    // dim3 dimGrid_fp16(C, Y_fp16, B);
    // input_fp16_conversion<<<dimGrid_fp16, dimBlock>>>(input_fp16, device_input, C, H, W);

    // cudaDeviceSynchronize();
    
    // conv_forward_kernel_fp16<<<dimGrid, dimBlock>>>(device_output, input_fp16, device_mask, B, M, C, H, W, K, S);
    // cudaFree(input_fp16);
    // --------- end of "FP 16 arithmetic" -----------

    // --------- start of "Input channel reduction: atomics" --------
    // dim3 dimBlockAtomic(ATOMIC_TILE_WIDTH, ATOMIC_TILE_WIDTH, C);
    // int W_grid_atomic = ceil(1.0 * W_out / ATOMIC_TILE_WIDTH);
    // int H_grid_atomic = ceil(1.0 * H_out / ATOMIC_TILE_WIDTH);
    // int Y_atomic = H_grid_atomic * W_grid_atomic;
    // dim3 dimGridAtomic(M, Y_atomic, B);
    // conv_forward_kernel_atomicAdd<<<dimGridAtomic, dimBlockAtomic>>>(device_output, device_input, device_mask, B, M, C, H, W, K, S);
    // --------- end of "Input channel reduction: atomics" ----------

    // --------- start of "Shared memory matrix multiplication and input matrix unrolling" ----------
    // int H_unroll = C * K * K;
    // int W_unroll = H_out * W_out;
    // float *input_unrolled;
    // cudaMalloc((void **)&input_unrolled, sizeof(float) * B * H_unroll * W_unroll); 
    // dim3 dimGrid_unroll(ceil((1.0 * C * W_out * H_out) / UNROLL_TILE_WIDTH), B, 1);
    // dim3 dimBlock_unroll(UNROLL_TILE_WIDTH, 1, 1);
    // input_unroll_kernel<<<dimGrid_unroll, dimBlock_unroll>>>(input_unrolled, device_input, B, C, H, W, K, S);
    
    // cudaDeviceSynchronize();

    // dim3 dimGrid_mul(ceil((float) W_unroll / MUL_TILE_WIDTH), ceil((float) M / MUL_TILE_WIDTH), B);
    // dim3 dimBlock_mul(MUL_TILE_WIDTH, MUL_TILE_WIDTH, 1);
    // matrix_multiply_shared<<<dimGrid_mul, dimBlock_mul>>>(device_mask, input_unrolled, device_output, M, H_unroll, H_unroll, W_unroll, M, W_unroll);
    
    // cudaFree(input_unrolled);
    // --------- end of "Shared memory matrix multiplication and input matrix unrolling" ------------

}


__host__ void GPUInterface::conv_forward_gpu_epilog(float *host_output, float *device_output, float *device_input, float *device_mask, const int B, const int M, const int C, const int H, const int W, const int K, const int S)
{
    // Copy the output back to host
    const int H_out = (H - K)/S + 1;
    const int W_out = (W - K)/S + 1;

    cudaMemcpy(host_output, device_output, (B * M * H_out * W_out) * sizeof(float), cudaMemcpyDeviceToHost);
    memCheck();

    // Free device memory
    cudaFree(device_input);
    memCheck();
    cudaFree(device_output);
    memCheck();
    cudaFree(device_mask);
    memCheck();    

}


__host__ void GPUInterface::get_device_properties()
{
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);

    for(int dev = 0; dev < deviceCount; dev++)
    {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, dev);

        std::cout<<"Device "<<dev<<" name: "<<deviceProp.name<<std::endl;
        std::cout<<"Computational capabilities: "<<deviceProp.major<<"."<<deviceProp.minor<<std::endl;
        std::cout<<"Max Global memory size: "<<deviceProp.totalGlobalMem<<std::endl;
        std::cout<<"Max Constant memory size: "<<deviceProp.totalConstMem<<std::endl;
        std::cout<<"Max Shared memory size per block: "<<deviceProp.sharedMemPerBlock<<std::endl;
        std::cout<<"Max threads per block: "<<deviceProp.maxThreadsPerBlock<<std::endl;
        std::cout<<"Max block dimensions: "<<deviceProp.maxThreadsDim[0]<<" x, "<<deviceProp.maxThreadsDim[1]<<" y, "<<deviceProp.maxThreadsDim[2]<<" z"<<std::endl;
        std::cout<<"Max grid dimensions: "<<deviceProp.maxGridSize[0]<<" x, "<<deviceProp.maxGridSize[1]<<" y, "<<deviceProp.maxGridSize[2]<<" z"<<std::endl;
        std::cout<<"Warp Size: "<<deviceProp.warpSize<<std::endl;
    }
}
