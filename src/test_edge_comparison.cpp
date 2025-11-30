#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#include "cpu_baselines.h"
#include "kernels.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

int main() {
    // Load image
    int width, height, channels;
    unsigned char* img = stbi_load("data/input/test.jpg", &width, &height, &channels, 1);
    
    if (!img) {
        std::cerr << "Failed to load image!" << std::endl;
        return 1;
    }
    
    std::cout << "=== SOBEL EDGE DETECTION COMPARISON ===\n";
    std::cout << "Image: " << width << "×" << height << " pixels\n\n";
    
    size_t imageSize = width * height * sizeof(unsigned char);
    
    // Allocate CPU output
    unsigned char* cpu_output = new unsigned char[width * height];
    unsigned char* gpu_output = new unsigned char[width * height];
    
    // ========== CPU SOBEL ==========
    auto cpu_start = std::chrono::high_resolution_clock::now();
    sobelCPU(img, cpu_output, width, height);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_time = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();
    
    stbi_write_jpg("data/output/edges_cpu.jpg", width, height, 1, cpu_output, 95);
    std::cout << "✓ CPU Sobel: " << cpu_time << " ms\n";
    
    // ========== GPU SOBEL ==========
    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, imageSize);
    cudaMalloc(&d_output, imageSize);
    
    // H2D transfer
    auto h2d_start = std::chrono::high_resolution_clock::now();
    cudaMemcpy(d_input, img, imageSize, cudaMemcpyHostToDevice);
    auto h2d_end = std::chrono::high_resolution_clock::now();
    double h2d_time = std::chrono::duration<double, std::milli>(h2d_end - h2d_start).count();
    
    // GPU kernel
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    sobelGPU(d_input, d_output, width, height);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float kernel_time = 0;
    cudaEventElapsedTime(&kernel_time, start, stop);
    
    // D2H transfer
    auto d2h_start = std::chrono::high_resolution_clock::now();
    cudaMemcpy(gpu_output, d_output, imageSize, cudaMemcpyDeviceToHost);
    auto d2h_end = std::chrono::high_resolution_clock::now();
    double d2h_time = std::chrono::duration<double, std::milli>(d2h_end - d2h_start).count();
    
    double gpu_total = h2d_time + kernel_time + d2h_time;
    
    stbi_write_jpg("data/output/edges_gpu.jpg", width, height, 1, gpu_output, 95);
    
    std::cout << "✓ GPU Sobel:\n";
    std::cout << "  - H2D transfer: " << h2d_time << " ms\n";
    std::cout << "  - Kernel time:  " << kernel_time << " ms\n";
    std::cout << "  - D2H transfer: " << d2h_time << " ms\n";
    std::cout << "  - Total GPU:    " << gpu_total << " ms\n";
    
    // Speedup
    double speedup = cpu_time / kernel_time;
    std::cout << "\n=== RESULTS ===\n";
    std::cout << "Speedup (kernel only): " << speedup << "×\n";
    std::cout << "Speedup (with transfers): " << (cpu_time / gpu_total) << "×\n";
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    stbi_image_free(img);
    delete[] cpu_output;
    delete[] gpu_output;
    
    return 0;
}