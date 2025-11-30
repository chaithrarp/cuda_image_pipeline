#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#include "../include/cpu_baselines.h"
#include "../include/kernels.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

void printHistogramComparison(int* hist_cpu, int* hist_gpu, const char* title) {
    std::cout << "\n" << title << "\n";
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
    
    int mismatches = 0;
    for (int i = 0; i < 256; i++) {
        if (hist_cpu[i] != hist_gpu[i]) {
            if (mismatches < 5) {
                printf("Bin %3d: CPU=%d  GPU=%d  MISMATCH!\n", 
                       i, hist_cpu[i], hist_gpu[i]);
            }
            mismatches++;
        }
    }
    
    if (mismatches == 0) {
        std::cout << "✓ All 256 bins match perfectly!\n";
    } else {
        std::cout << "✗ " << mismatches << " bins differ!\n";
    }
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
}

int main() {
    const char* input_path = "data/input/test.jpg";
    
    // Load image
    int width, height, channels;
    unsigned char* input = stbi_load(input_path, &width, &height, &channels, 0);
    
    if (!input) {
        std::cerr << "Failed to load image: " << input_path << std::endl;
        return 1;
    }
    
    std::cout << "Loaded image: " << width << "x" << height 
              << " (" << channels << " channels)\n";
    
    int size = width * height;
    
    // Convert to grayscale first
    unsigned char* grayscale = new unsigned char[size];
    grayscaleCPU(input, grayscale, width, height, channels);
    
    std::cout << "\n━━━━━━━━━━━━━ HISTOGRAM COMPUTATION ━━━━━━━━━━━━━\n";
    
    // ============ CPU Single-Thread ============
    int hist_cpu[256] = {0};
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < size; i++) {
        hist_cpu[grayscale[i]]++;
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    double time_cpu = std::chrono::duration<double, std::milli>(end - start).count();
    
    std::cout << "[CPU Single-Thread] Histogram time: " << time_cpu << " ms\n";
    
    // ============ CPU OpenMP ============
    int hist_openmp[256] = {0};
    start = std::chrono::high_resolution_clock::now();
    
    #pragma omp parallel
    {
        int local[256] = {0};
        #pragma omp for nowait
        for (int i = 0; i < size; i++) {
            local[grayscale[i]]++;
        }
        #pragma omp critical
        for (int i = 0; i < 256; i++) {
            hist_openmp[i] += local[i];
        }
    }
    
    end = std::chrono::high_resolution_clock::now();
    double time_openmp = std::chrono::duration<double, std::milli>(end - start).count();
    
    std::cout << "[CPU OpenMP] Histogram time: " << time_openmp << " ms\n";
    
    // ============ GPU ============
    unsigned char* d_input;
    int* d_histogram;
    
    CUDA_CHECK(cudaMalloc(&d_input, size));
    CUDA_CHECK(cudaMalloc(&d_histogram, 256 * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_histogram, 0, 256 * sizeof(int)));
    
    // Timing events
    cudaEvent_t start_event, stop_event;
    CUDA_CHECK(cudaEventCreate(&start_event));
    CUDA_CHECK(cudaEventCreate(&stop_event));
    
    // H2D transfer
    auto h2d_start = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(d_input, grayscale, size, cudaMemcpyHostToDevice));
    auto h2d_end = std::chrono::high_resolution_clock::now();
    double time_h2d = std::chrono::duration<double, std::milli>(h2d_end - h2d_start).count();
    
    // Kernel configuration
    dim3 blockSize(16, 16);  // 256 threads per block
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    std::cout << "\nGPU Configuration:\n";
    std::cout << "  Block size: " << blockSize.x << "x" << blockSize.y 
              << " (" << blockSize.x * blockSize.y << " threads)\n";
    std::cout << "  Grid size: " << gridSize.x << "x" << gridSize.y 
              << " (" << gridSize.x * gridSize.y << " blocks)\n";
    std::cout << "  Shared memory per block: 1024 bytes (256 int bins)\n";
    
    // Warm-up run
    histogramKernel<<<gridSize, blockSize>>>(d_input, d_histogram, width, height);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(d_histogram, 0, 256 * sizeof(int)));
    
    // Timed run
    CUDA_CHECK(cudaEventRecord(start_event));
    histogramKernel<<<gridSize, blockSize>>>(d_input, d_histogram, width, height);
    CUDA_CHECK(cudaEventRecord(stop_event));
    CUDA_CHECK(cudaEventSynchronize(stop_event));
    
    float time_kernel_ms;
    CUDA_CHECK(cudaEventElapsedTime(&time_kernel_ms, start_event, stop_event));
    
    // D2H transfer
    int hist_gpu[256];
    auto d2h_start = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(hist_gpu, d_histogram, 256 * sizeof(int), cudaMemcpyDeviceToHost));
    auto d2h_end = std::chrono::high_resolution_clock::now();
    double time_d2h = std::chrono::duration<double, std::milli>(d2h_end - d2h_start).count();
    
    double time_gpu_total = time_h2d + time_kernel_ms + time_d2h;
    
    std::cout << "\n[GPU] Histogram breakdown:\n";
    std::cout << "  H2D transfer: " << time_h2d << " ms\n";
    std::cout << "  Kernel time:  " << time_kernel_ms << " ms\n";
    std::cout << "  D2H transfer: " << time_d2h << " ms\n";
    std::cout << "  Total time:   " << time_gpu_total << " ms\n";
    
    // ============ Results Table ============
    std::cout << "\n━━━━━━━━━━━━━━━━━━━ RESULTS ━━━━━━━━━━━━━━━━━━━━\n";
    printf("%-20s %10s %12s\n", "Method", "Time (ms)", "Speedup");
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
    printf("%-20s %10.3f %12s\n", "CPU Single-Thread", time_cpu, "1.00x");
    printf("%-20s %10.3f %12.2fx\n", "CPU OpenMP", time_openmp, time_cpu/time_openmp);
    printf("%-20s %10.3f %12.2fx\n", "GPU Kernel Only", time_kernel_ms, time_cpu/time_kernel_ms);
    printf("%-20s %10.3f %12.2fx\n", "GPU Total (+ xfer)", time_gpu_total, time_cpu/time_gpu_total);
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
    
    // Verify correctness
    printHistogramComparison(hist_cpu, hist_gpu, "CPU vs GPU Verification");
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_histogram);
    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);
    delete[] grayscale;
    stbi_image_free(input);
    
    return 0;
}