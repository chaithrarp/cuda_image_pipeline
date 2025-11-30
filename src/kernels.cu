#include <cstdio>         
#include <stdio.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <thrust/device_vector.h>
#include <thrust/scan.h>
#include <thrust/extrema.h>
#include <cmath>

__global__ void grayscaleKernel(const unsigned char* input,
                                unsigned char* output,
                                int width, int height)
{
    // Calculate pixel position
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Boundary check
    if (x >= width || y >= height) return;
    
    // Calculate indices
    int idx = y * width + x;        // Output index (grayscale)
    int rgb_idx = idx * 3;          // Input index (RGB)
    
    // Read RGB values (coalesced memory access)
    unsigned char r = input[rgb_idx];
    unsigned char g = input[rgb_idx + 1];
    unsigned char b = input[rgb_idx + 2];
    
    // Convert to grayscale using standard weights
    // Formula: 0.299*R + 0.587*G + 0.114*B
    unsigned char gray = (unsigned char)(0.299f * r + 0.587f * g + 0.114f * b);
    
    // Write result
    output[idx] = gray;
}

// Helper function with timing
void launchGrayscaleKernel(const unsigned char* d_input,
                          unsigned char* d_output,
                          int width, int height,
                          float* kernel_time_ms)
{
    // Configure kernel launch
    dim3 blockSize(32, 32);  // 1024 threads per block
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // Record start
    cudaEventRecord(start);
    
    // Launch kernel
    grayscaleKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height);
    
    // Record stop
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    // Calculate elapsed time
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    if (kernel_time_ms != nullptr) {
        *kernel_time_ms = milliseconds;
    }
    
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
    }
}
// GPU Histogram with Privatized Shared Memory
__global__ void histogramKernel(const unsigned char* input,
                                int* histogram,
                                int width, int height)
{
    // Shared memory: 256 bins per block (1 KB)
    __shared__ int local_hist[256];
    
    int tid = threadIdx.x + threadIdx.y * blockDim.x;
    int blockSize = blockDim.x * blockDim.y;
    
    // Step 1: Zero out local histogram (parallel)
    for (int i = tid; i < 256; i += blockSize) {
        local_hist[i] = 0;
    }
    __syncthreads();
    
    // Step 2: Compute pixel index
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int idx = y * width + x;
    
    // Step 3: Update local histogram (shared memory atomic)
    if (x < width && y < height) {
        unsigned char pixel = input[idx];
        atomicAdd(&local_hist[pixel], 1);
    }
    __syncthreads();
    
    // Step 4: Merge local histogram to global (one thread per bin)
    for (int i = tid; i < 256; i += blockSize) {
        if (local_hist[i] > 0) {
            atomicAdd(&histogram[i], local_hist[i]);
        }
    }
}
#include <thrust/device_vector.h>
#include <thrust/scan.h>
#include <thrust/extrema.h>

// Kernel to apply histogram equalization using CDF
__global__ void equalizeKernel(const unsigned char* input,
                               unsigned char* output,
                               const int* cdf,
                               int width, int height,
                               int cdf_min) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int idx = y * width + x;
        unsigned char pixel_val = input[idx];
        
        // Histogram equalization formula: (cdf[v] - cdf_min) * 255 / (total_pixels - cdf_min)
        int total_pixels = width * height;
        int new_val = ((cdf[pixel_val] - cdf_min) * 255) / (total_pixels - cdf_min);
        
        // Clamp to [0, 255]
        output[idx] = (unsigned char)(new_val < 0 ? 0 : (new_val > 255 ? 255 : new_val));
    }
}

// Complete GPU histogram equalization pipeline
// Complete GPU histogram equalization pipeline
void histogram_equalization_gpu(const unsigned char* input,
                               unsigned char* output,
                               int width, int height,
                               float* kernel_time_ms) {
    const int HISTOGRAM_SIZE = 256;
    int total_pixels = width * height;
    
    // Allocate device memory
    unsigned char *d_input, *d_output;
    int *d_histogram;
    
    cudaMalloc(&d_input, total_pixels * sizeof(unsigned char));
    cudaMalloc(&d_output, total_pixels * sizeof(unsigned char));
    cudaMalloc(&d_histogram, HISTOGRAM_SIZE * sizeof(int));
    
    // Copy input to device
    cudaMemcpy(d_input, input, total_pixels * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemset(d_histogram, 0, HISTOGRAM_SIZE * sizeof(int));
    
    // Start timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    
    // Step 1: Compute histogram (FIX: Use 2D blocks!)
    dim3 blockSize(16, 16);  // 256 threads per block
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    histogramKernel<<<gridSize, blockSize>>>(d_input, d_histogram, width, height);
    
    // Step 2: Compute CDF using Thrust exclusive_scan
    thrust::device_ptr<int> hist_ptr(d_histogram);
    thrust::device_vector<int> cdf(HISTOGRAM_SIZE);
    thrust::inclusive_scan(hist_ptr, hist_ptr + HISTOGRAM_SIZE, cdf.begin());

    // Step 3: Find minimum non-zero CDF value (FIX: Copy entire CDF once!)
    int h_cdf[HISTOGRAM_SIZE];
    cudaMemcpy(h_cdf, thrust::raw_pointer_cast(cdf.data()), 
               HISTOGRAM_SIZE * sizeof(int), cudaMemcpyDeviceToHost);
    
    int cdf_min = 0;
    for (int i = 0; i < HISTOGRAM_SIZE; i++) {
        if (h_cdf[i] > 0) {
            cdf_min = h_cdf[i];
            break;
        }
    }
    
    // Step 4: Apply equalization
    dim3 block2D(16, 16);
    dim3 grid2D((width + block2D.x - 1) / block2D.x,
                (height + block2D.y - 1) / block2D.y);
    equalizeKernel<<<grid2D, block2D>>>(d_input, d_output, 
                                        thrust::raw_pointer_cast(cdf.data()),
                                        width, height, cdf_min);
    
    // Stop timing
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(kernel_time_ms, start, stop);
    
    // Copy result back
    cudaMemcpy(output, d_output, total_pixels * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_histogram);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}
// Gaussian Blur - Naive GPU kernel (global memory only)
__global__ void gaussianBlurKernel(const unsigned char* input,
                                   unsigned char* output,
                                   const float* kernel,
                                   int width, int height,
                                   int kernel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    int half = kernel_size / 2;
    float sum = 0.0f;
    
    // Apply convolution
    for (int ky = -half; ky <= half; ky++) {
        for (int kx = -half; kx <= half; kx++) {
            // Clamp borders (repeat edge pixels)
            int ix = min(max(x + kx, 0), width - 1);
            int iy = min(max(y + ky, 0), height - 1);
            
            unsigned char pixel = input[iy * width + ix];
            float weight = kernel[(ky + half) * kernel_size + (kx + half)];
            sum += pixel * weight;
        }
    }
    
    // Clamp result to [0, 255]
    output[y * width + x] = (unsigned char)(fminf(fmaxf(sum, 0.0f), 255.0f));
}

// Helper: Generate Gaussian kernel on CPU (same as CPU version)
void generate_gaussian_kernel_gpu(float* kernel, int size, float sigma) {
    int half = size / 2;
    float sum = 0.0f;
    
    for (int y = -half; y <= half; y++) {
        for (int x = -half; x <= half; x++) {
            float exponent = -(x*x + y*y) / (2.0f * sigma * sigma);
            float value = expf(exponent);
            kernel[(y + half) * size + (x + half)] = value;
            sum += value;
        }
    }
    
    // Normalize
    for (int i = 0; i < size * size; i++) {
        kernel[i] /= sum;
    }
}

// Complete GPU Gaussian blur pipeline
void gaussian_blur_gpu(const unsigned char* input,
                      unsigned char* output,
                      int width, int height,
                      int kernel_size,
                      float sigma,
                      float* kernel_time_ms,
                      float* transfer_time_ms) {
    int total_pixels = width * height;
    int kernel_elements = kernel_size * kernel_size;
    
    // Generate Gaussian kernel on CPU
    float* h_kernel = new float[kernel_elements];
    generate_gaussian_kernel_gpu(h_kernel, kernel_size, sigma);
    
    // Allocate device memory
    unsigned char *d_input, *d_output;
    float *d_kernel;
    
    cudaMalloc(&d_input, total_pixels * sizeof(unsigned char));
    cudaMalloc(&d_output, total_pixels * sizeof(unsigned char));
    cudaMalloc(&d_kernel, kernel_elements * sizeof(float));
    
    // Timing events
    cudaEvent_t start_transfer, end_transfer, start_kernel, end_kernel;
    cudaEventCreate(&start_transfer);
    cudaEventCreate(&end_transfer);
    cudaEventCreate(&start_kernel);
    cudaEventCreate(&end_kernel);
    
    // --- H2D Transfer ---
    cudaEventRecord(start_transfer);
    cudaMemcpy(d_input, input, total_pixels * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, h_kernel, kernel_elements * sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(end_transfer);
    cudaEventSynchronize(end_transfer);
    
    float h2d_time = 0.0f;
    cudaEventElapsedTime(&h2d_time, start_transfer, end_transfer);
    
    // --- GPU Kernel ---
    dim3 blockSize(16, 16);  // 256 threads per block
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    cudaEventRecord(start_kernel);
    gaussianBlurKernel<<<gridSize, blockSize>>>(d_input, d_output, d_kernel, 
                                                 width, height, kernel_size);
    cudaEventRecord(end_kernel);
    cudaEventSynchronize(end_kernel);
    
    cudaEventElapsedTime(kernel_time_ms, start_kernel, end_kernel);
    
    // --- D2H Transfer ---
    cudaEventRecord(start_transfer);
    cudaMemcpy(output, d_output, total_pixels * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaEventRecord(end_transfer);
    cudaEventSynchronize(end_transfer);
    
    float d2h_time = 0.0f;
    cudaEventElapsedTime(&d2h_time, start_transfer, end_transfer);
    
    *transfer_time_ms = h2d_time + d2h_time;
    
    // Cleanup
    delete[] h_kernel;
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);
    cudaEventDestroy(start_transfer);
    cudaEventDestroy(end_transfer);
    cudaEventDestroy(start_kernel);
    cudaEventDestroy(end_kernel);
}
// Gaussian Blur - Shared Memory Optimized
__global__ void gaussianBlurKernelShared(const unsigned char* input,
                                         unsigned char* output,
                                         const float* kernel,
                                         int width, int height,
                                         int kernel_size) {
    // Shared memory tile (16x16 block + 2-pixel apron on each side for 5x5 kernel)
    __shared__ unsigned char tile[20][20];
    
    int half = kernel_size / 2;  // 2 for 5x5 kernel
    
    // Global position of this thread's output pixel
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Shared memory position (account for apron)
    int tx = threadIdx.x + half;
    int ty = threadIdx.y + half;
    
    // --- Step 1: Load center tile ---
    if (x < width && y < height) {
        tile[ty][tx] = input[y * width + x];
    }
    
    // --- Step 2: Load apron/borders (each thread loads extra border pixels) ---
    // Left apron
    if (threadIdx.x < half) {
        int apron_x = max(x - half, 0);
        if (y < height) {
            tile[ty][threadIdx.x] = input[y * width + apron_x];
        }
    }
    
    // Right apron
    if (threadIdx.x < half) {
        int apron_x = min(x + blockDim.x, width - 1);
        if (y < height) {
            tile[ty][tx + blockDim.x] = input[y * width + apron_x];
        }
    }
    
    // Top apron
    if (threadIdx.y < half) {
        int apron_y = max(y - half, 0);
        if (x < width) {
            tile[threadIdx.y][tx] = input[apron_y * width + x];
        }
    }
    
    // Bottom apron
    if (threadIdx.y < half) {
        int apron_y = min(y + blockDim.y, height - 1);
        if (x < width) {
            tile[ty + blockDim.y][tx] = input[apron_y * width + x];
        }
    }
    
    // Corner aprons (4 corners)
    if (threadIdx.x < half && threadIdx.y < half) {
        // Top-left
        tile[threadIdx.y][threadIdx.x] = input[max(y - half, 0) * width + max(x - half, 0)];
        
        // Top-right
        tile[threadIdx.y][tx + blockDim.x] = input[max(y - half, 0) * width + min(x + blockDim.x, width - 1)];
        
        // Bottom-left
        tile[ty + blockDim.y][threadIdx.x] = input[min(y + blockDim.y, height - 1) * width + max(x - half, 0)];
        
        // Bottom-right
        tile[ty + blockDim.y][tx + blockDim.x] = input[min(y + blockDim.y, height - 1) * width + min(x + blockDim.x, width - 1)];
    }
    
    __syncthreads();  // Wait for all threads to finish loading
    
    // --- Step 3: Apply convolution using shared memory ---
    if (x >= width || y >= height) return;
    
    float sum = 0.0f;
    for (int ky = -half; ky <= half; ky++) {
        for (int kx = -half; kx <= half; kx++) {
            // Read from shared memory (no global memory access!)
            unsigned char pixel = tile[ty + ky][tx + kx];
            float weight = kernel[(ky + half) * kernel_size + (kx + half)];
            sum += pixel * weight;
        }
    }
    
    output[y * width + x] = (unsigned char)(fminf(fmaxf(sum, 0.0f), 255.0f));
}

// Wrapper for shared memory version
void gaussian_blur_gpu_shared(const unsigned char* input,
                             unsigned char* output,
                             int width, int height,
                             int kernel_size,
                             float sigma,
                             float* kernel_time_ms,
                             float* transfer_time_ms) {
    int total_pixels = width * height;
    int kernel_elements = kernel_size * kernel_size;
    
    // Generate Gaussian kernel on CPU
    float* h_kernel = new float[kernel_elements];
    generate_gaussian_kernel_gpu(h_kernel, kernel_size, sigma);
    
    // Allocate device memory
    unsigned char *d_input, *d_output;
    float *d_kernel;
    
    cudaMalloc(&d_input, total_pixels * sizeof(unsigned char));
    cudaMalloc(&d_output, total_pixels * sizeof(unsigned char));
    cudaMalloc(&d_kernel, kernel_elements * sizeof(float));
    
    // Timing events
    cudaEvent_t start_transfer, end_transfer, start_kernel, end_kernel;
    cudaEventCreate(&start_transfer);
    cudaEventCreate(&end_transfer);
    cudaEventCreate(&start_kernel);
    cudaEventCreate(&end_kernel);
    
    // H2D Transfer
    cudaEventRecord(start_transfer);
    cudaMemcpy(d_input, input, total_pixels * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, h_kernel, kernel_elements * sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(end_transfer);
    cudaEventSynchronize(end_transfer);
    
    float h2d_time = 0.0f;
    cudaEventElapsedTime(&h2d_time, start_transfer, end_transfer);
    
    // GPU Kernel (shared memory version)
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    cudaEventRecord(start_kernel);
    gaussianBlurKernelShared<<<gridSize, blockSize>>>(d_input, d_output, d_kernel, 
                                                       width, height, kernel_size);
    cudaEventRecord(end_kernel);
    cudaEventSynchronize(end_kernel);
    
    cudaEventElapsedTime(kernel_time_ms, start_kernel, end_kernel);
    
    // D2H Transfer
    cudaEventRecord(start_transfer);
    cudaMemcpy(output, d_output, total_pixels * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaEventRecord(end_transfer);
    cudaEventSynchronize(end_transfer);
    
    float d2h_time = 0.0f;
    cudaEventElapsedTime(&d2h_time, start_transfer, end_transfer);
    
    *transfer_time_ms = h2d_time + d2h_time;
    
    // Cleanup
    delete[] h_kernel;
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);
    cudaEventDestroy(start_transfer);
    cudaEventDestroy(end_transfer);
    cudaEventDestroy(start_kernel);
    cudaEventDestroy(end_kernel);
}

// ========== IM2COL + cuBLAS GAUSSIAN BLUR ==========

// im2col kernel: Transform image patches into columns for matrix multiplication
__global__ void im2colKernel(const unsigned char* input,
                             float* output_cols,
                             int width, int height,
                             int kernel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    int half = kernel_size / 2;
    int out_idx = (y * width + x) * (kernel_size * kernel_size);
    
    // Extract patch around (x, y) and flatten it
    for (int ky = -half; ky <= half; ky++) {
        for (int kx = -half; kx <= half; kx++) {
            int ix = min(max(x + kx, 0), width - 1);
            int iy = min(max(y + ky, 0), height - 1);
            
            unsigned char pixel = input[iy * width + ix];
            output_cols[out_idx++] = (float)pixel;
        }
    }
}

// col2im kernel: Reshape GEMM result back to image
__global__ void col2imKernel(const float* input_cols,
                             unsigned char* output,
                             int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = width * height;
    
    if (idx >= total) return;
    
    float val = input_cols[idx];
    output[idx] = (unsigned char)(fminf(fmaxf(val, 0.0f), 255.0f));
}

// cuBLAS-based Gaussian blur using im2col + GEMM
void gaussian_blur_cublas(const unsigned char* input,
                         unsigned char* output,
                         int width, int height,
                         int kernel_size,
                         float sigma,
                         float* kernel_time_ms,
                         float* total_time_ms) {
    
    int total_pixels = width * height;
    int kernel_elements = kernel_size * kernel_size;
    
    // Generate Gaussian kernel on CPU
    float* h_kernel = new float[kernel_elements];
    generate_gaussian_kernel_gpu(h_kernel, kernel_size, sigma);
    
    // Allocate device memory
    unsigned char *d_input, *d_output;
    float *d_cols, *d_result, *d_kernel_flat;
    
    cudaMalloc(&d_input, total_pixels * sizeof(unsigned char));
    cudaMalloc(&d_output, total_pixels * sizeof(unsigned char));
    cudaMalloc(&d_cols, total_pixels * kernel_elements * sizeof(float));      // im2col output
    cudaMalloc(&d_result, total_pixels * sizeof(float));                      // GEMM output
    cudaMalloc(&d_kernel_flat, kernel_elements * sizeof(float));              // Kernel as vector
    
    // Timing
    cudaEvent_t start_total, end_total, start_kernel, end_kernel;
    cudaEventCreate(&start_total);
    cudaEventCreate(&end_total);
    cudaEventCreate(&start_kernel);
    cudaEventCreate(&end_kernel);
    
    cudaEventRecord(start_total);
    
    // Transfer to device
    cudaMemcpy(d_input, input, total_pixels * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel_flat, h_kernel, kernel_elements * sizeof(float), cudaMemcpyHostToDevice);
    
    // === Step 1: im2col transformation ===
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    cudaEventRecord(start_kernel);
    im2colKernel<<<gridSize, blockSize>>>(d_input, d_cols, width, height, kernel_size);
    
    // === Step 2: cuBLAS GEMM (Matrix multiplication) ===
    // d_result = d_cols * d_kernel_flat^T
    // d_cols is (total_pixels × kernel_elements)
    // d_kernel_flat is (kernel_elements × 1), transposed to (1 × kernel_elements)
    // Result is (total_pixels × 1)
    
    cublasHandle_t handle;
    cublasCreate(&handle);
    
    float alpha = 1.0f;
    float beta = 0.0f;
    
    // cublasSgemv: matrix-vector multiply
    // y = alpha * A * x + beta * y
    // where A is (total_pixels × kernel_elements), x is (kernel_elements × 1)
    cublasSgemv(handle,
                CUBLAS_OP_N,                    // No transpose
                total_pixels,                   // Rows of A
                kernel_elements,                // Cols of A
                &alpha,
                d_cols,                         // Matrix A
                total_pixels,                   // Leading dimension of A
                d_kernel_flat,                  // Vector x
                1,                              // Stride
                &beta,
                d_result,                       // Output vector y
                1);                             // Stride
    
    // === Step 3: col2im (reshape back to image) ===
    int blockSize1D = 256;
    int gridSize1D = (total_pixels + blockSize1D - 1) / blockSize1D;
    col2imKernel<<<gridSize1D, blockSize1D>>>(d_result, d_output, width, height);
    
    cudaEventRecord(end_kernel);
    cudaEventSynchronize(end_kernel);
    
    cudaEventElapsedTime(kernel_time_ms, start_kernel, end_kernel);
    
    // Transfer back
    cudaMemcpy(output, d_output, total_pixels * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    
    cudaEventRecord(end_total);
    cudaEventSynchronize(end_total);
    
    cudaEventElapsedTime(total_time_ms, start_total, end_total);
    
    // Cleanup
    cublasDestroy(handle);
    delete[] h_kernel;
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_cols);
    cudaFree(d_result);
    cudaFree(d_kernel_flat);
    cudaEventDestroy(start_total);
    cudaEventDestroy(end_total);
    cudaEventDestroy(start_kernel);
    cudaEventDestroy(end_kernel);
}


__global__ void sobelKernel(unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    // Sobel kernels
    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    
    int sumX = 0, sumY = 0;
    
    // Apply 3×3 convolution with zero padding
    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int px = x + kx;
            int py = y + ky;
            
            unsigned char pixel = 0;
            if (px >= 0 && px < width && py >= 0 && py < height) {
                pixel = input[py * width + px];
            }
            
            sumX += pixel * Gx[ky + 1][kx + 1];
            sumY += pixel * Gy[ky + 1][kx + 1];
        }
    }
    
    // Gradient magnitude
    int magnitude = (int)sqrtf((float)(sumX * sumX + sumY * sumY));
    output[y * width + x] = (magnitude > 255) ? 255 : (unsigned char)magnitude;
}

void sobelGPU(unsigned char* d_input, unsigned char* d_output, int width, int height) {
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                  (height + blockSize.y - 1) / blockSize.y);
    
    sobelKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height);
    cudaDeviceSynchronize();
}
// ========== WRAPPER FUNCTIONS FOR PIPELINE ==========

void grayscaleGPU(unsigned char* d_input, unsigned char* d_output, int width, int height) {
    dim3 blockSize(32, 32);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    grayscaleKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height);
    cudaDeviceSynchronize();
}

void histogramEqualizationGPU(unsigned char* d_input, unsigned char* d_output, int width, int height) {
    // Use your existing histogram_equalization_gpu but adapt for device pointers
    const int HISTOGRAM_SIZE = 256;
    int total_pixels = width * height;
    
    int *d_histogram;
    cudaMalloc(&d_histogram, HISTOGRAM_SIZE * sizeof(int));
    cudaMemset(d_histogram, 0, HISTOGRAM_SIZE * sizeof(int));
    
    // Compute histogram
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    histogramKernel<<<gridSize, blockSize>>>(d_input, d_histogram, width, height);
    
    // Compute CDF using Thrust
    thrust::device_ptr<int> hist_ptr(d_histogram);
    thrust::device_vector<int> cdf(HISTOGRAM_SIZE);
    thrust::inclusive_scan(hist_ptr, hist_ptr + HISTOGRAM_SIZE, cdf.begin());
    
    // Find minimum non-zero CDF value
    int h_cdf[HISTOGRAM_SIZE];
    cudaMemcpy(h_cdf, thrust::raw_pointer_cast(cdf.data()), 
               HISTOGRAM_SIZE * sizeof(int), cudaMemcpyDeviceToHost);
    
    int cdf_min = 0;
    for (int i = 0; i < HISTOGRAM_SIZE; i++) {
        if (h_cdf[i] > 0) {
            cdf_min = h_cdf[i];
            break;
        }
    }
    
    // Apply equalization
    equalizeKernel<<<gridSize, blockSize>>>(d_input, d_output, 
                                            thrust::raw_pointer_cast(cdf.data()),
                                            width, height, cdf_min);
    cudaDeviceSynchronize();
    
    cudaFree(d_histogram);
}

void gaussianBlurGPU(unsigned char* d_input, unsigned char* d_output, int width, int height) {
    int kernel_size = 5;
    float sigma = 1.0f;
    int kernel_elements = kernel_size * kernel_size;
    
    // Generate Gaussian kernel on CPU
    float* h_kernel = new float[kernel_elements];
    generate_gaussian_kernel_gpu(h_kernel, kernel_size, sigma);
    
    // Copy kernel to device
    float *d_kernel;
    cudaMalloc(&d_kernel, kernel_elements * sizeof(float));
    cudaMemcpy(d_kernel, h_kernel, kernel_elements * sizeof(float), cudaMemcpyHostToDevice);
    
    // Launch kernel
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    gaussianBlurKernelShared<<<gridSize, blockSize>>>(d_input, d_output, d_kernel, 
                                                       width, height, kernel_size);
    cudaDeviceSynchronize();
    
    // Cleanup
    delete[] h_kernel;
    cudaFree(d_kernel);
}

void imageProcessingPipeline(unsigned char* d_input, unsigned char* d_output, 
                             int width, int height, int channels) {
    
    // Allocate intermediate GPU buffers
    unsigned char* d_grayscale;
    unsigned char* d_equalized;
    unsigned char* d_blurred;
    
    size_t graySize = width * height * sizeof(unsigned char);
    
    cudaMalloc(&d_grayscale, graySize);
    cudaMalloc(&d_equalized, graySize);
    cudaMalloc(&d_blurred, graySize);
    
    // Stage 1: RGB to Grayscale
    if (channels == 3) {
        grayscaleGPU(d_input, d_grayscale, width, height);
    } else {
        // Already grayscale, just copy
        cudaMemcpy(d_grayscale, d_input, graySize, cudaMemcpyDeviceToDevice);
    }
    
    // Stage 2: Histogram Equalization
    histogramEqualizationGPU(d_grayscale, d_equalized, width, height);
    
    // Stage 3: Gaussian Blur
    gaussianBlurGPU(d_equalized, d_blurred, width, height);
    
    // Stage 4: Edge Detection (Sobel)
    sobelGPU(d_blurred, d_output, width, height);
    
    // Cleanup intermediate buffers
    cudaFree(d_grayscale);
    cudaFree(d_equalized);
    cudaFree(d_blurred);
}
