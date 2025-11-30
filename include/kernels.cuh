#ifndef KERNELS_CUH
#define KERNELS_CUH

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// ============================================================================
// GRAYSCALE CONVERSION
// ============================================================================
__global__ void grayscaleKernel(const unsigned char* input,
                                unsigned char* output,
                                int width, int height);

void launchGrayscaleKernel(const unsigned char* d_input,
                           unsigned char* d_output,
                           int width, int height,
                           float* kernel_time_ms);

// ============================================================================
// HISTOGRAM EQUALIZATION
// ============================================================================
__global__ void histogramKernel(const unsigned char* input,
                                int* histogram,
                                int width, int height);

__global__ void equalizeKernel(const unsigned char* input,
                               unsigned char* output,
                               const int* cdf,
                               int width, int height,
                               int cdf_min);

void histogram_equalization_gpu(const unsigned char* input,
                                unsigned char* output,
                                int width, int height,
                                float* kernel_time_ms);

// ============================================================================
// GAUSSIAN BLUR
// ============================================================================
// Helper: Generate Gaussian kernel (CPU-side)
void generate_gaussian_kernel_gpu(float* kernel, int size, float sigma);

// Naive GPU blur
__global__ void gaussianBlurKernel(const unsigned char* input,
                                   unsigned char* output,
                                   const float* kernel,
                                   int width, int height,
                                   int kernel_size);

void gaussian_blur_gpu(const unsigned char* input,
                      unsigned char* output,
                      int width, int height,
                      int kernel_size,
                      float sigma,
                      float* kernel_time_ms,
                      float* transfer_time_ms);

// Shared memory optimized blur
__global__ void gaussianBlurKernelShared(const unsigned char* input,
                                         unsigned char* output,
                                         const float* kernel,
                                         int width, int height,
                                         int kernel_size);

void gaussian_blur_gpu_shared(const unsigned char* input,
                             unsigned char* output,
                             int width, int height,
                             int kernel_size,
                             float sigma,
                             float* kernel_time_ms,
                             float* transfer_time_ms);

// cuBLAS im2col + GEMM blur
void gaussian_blur_cublas(const unsigned char* input,
                         unsigned char* output,
                         int width, int height,
                         int kernel_size,
                         float sigma,
                         float* kernel_time_ms,
                         float* total_time_ms);

// ============================================================================
// SOBEL EDGE DETECTION
// ============================================================================
__global__ void sobelKernel(unsigned char* input, unsigned char* output, int width, int height);

void sobelGPU(unsigned char* d_input, unsigned char* d_output, int width, int height);

// ============================================================================
// PIPELINE WRAPPER FUNCTIONS (used by main_interactive.cu)
// ============================================================================
void grayscaleGPU(unsigned char* d_input, unsigned char* d_output, int width, int height);
void histogramEqualizationGPU(unsigned char* d_input, unsigned char* d_output, int width, int height);
void gaussianBlurGPU(unsigned char* d_input, unsigned char* d_output, int width, int height);

// ============================================================================
// FULL PIPELINE (CHAINED ON GPU - NO INTERMEDIATE H2D/D2H)
// ============================================================================
void imageProcessingPipeline(unsigned char* d_input, unsigned char* d_output, 
                             int width, int height, int channels);

#endif // KERNELS_CUH