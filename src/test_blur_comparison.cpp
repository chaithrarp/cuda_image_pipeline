#include <iostream>
#include <chrono>
#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../include/stb_image_write.h"
#include "../include/kernels.cuh"
#include "../include/cpu_baselines.h"

int main() {
    // Load test image
    int width, height, channels;
    unsigned char* img = stbi_load("data/input/test.jpg", &width, &height, &channels, 1);
    
    if (!img) {
        std::cerr << "Error: Cannot load test.jpg\n";
        return 1;
    }
    
    std::cout << "Image size: " << width << "x" << height << "\n";
    std::cout << "Kernel: 5x5 Gaussian (sigma=1.5)\n\n";
    
    // Prepare outputs
    unsigned char* output_cpu = new unsigned char[width * height];
    unsigned char* output_gpu_naive = new unsigned char[width * height];
    unsigned char* output_gpu_shared = new unsigned char[width * height];
    
    // --- CPU Version ---
    auto start_cpu = std::chrono::high_resolution_clock::now();
    gaussian_blur_cpu(img, output_cpu, width, height, 5, 1.5f);
    auto end_cpu = std::chrono::high_resolution_clock::now();
    float cpu_time = std::chrono::duration<float, std::milli>(end_cpu - start_cpu).count();
    
    // --- GPU Naive ---
    float naive_kernel_time = 0.0f, naive_transfer_time = 0.0f;
    gaussian_blur_gpu(img, output_gpu_naive, width, height, 5, 1.5f, 
                     &naive_kernel_time, &naive_transfer_time);
    
    // --- GPU Shared Memory ---
    float shared_kernel_time = 0.0f, shared_transfer_time = 0.0f;
    gaussian_blur_gpu_shared(img, output_gpu_shared, width, height, 5, 1.5f, 
                            &shared_kernel_time, &shared_transfer_time);
    
    // Save outputs
    stbi_write_jpg("data/output/blur_cpu.jpg", width, height, 1, output_cpu, 95);
    stbi_write_jpg("data/output/blur_gpu_naive.jpg", width, height, 1, output_gpu_naive, 95);
    stbi_write_jpg("data/output/blur_gpu_shared.jpg", width, height, 1, output_gpu_shared, 95);
    
    // Compare results
    int diff_naive = 0, diff_shared = 0;
    for (int i = 0; i < width * height; i++) {
        if (abs(output_cpu[i] - output_gpu_naive[i]) > 1) diff_naive++;
        if (abs(output_cpu[i] - output_gpu_shared[i]) > 1) diff_shared++;
    }
    
    // Results
    std::cout << "=== GAUSSIAN BLUR COMPARISON ===\n\n";
    
    std::cout << "CPU:\n";
    std::cout << "  Time: " << cpu_time << " ms\n\n";
    
    std::cout << "GPU Naive (global memory):\n";
    std::cout << "  Kernel time:   " << naive_kernel_time << " ms\n";
    std::cout << "  Transfer time: " << naive_transfer_time << " ms\n";
    std::cout << "  Total time:    " << (naive_kernel_time + naive_transfer_time) << " ms\n";
    std::cout << "  Speedup:       " << cpu_time / (naive_kernel_time + naive_transfer_time) << "x\n";
    std::cout << "  Differences:   " << diff_naive << " pixels\n\n";
    
    std::cout << "GPU Shared Memory:\n";
    std::cout << "  Kernel time:   " << shared_kernel_time << " ms\n";
    std::cout << "  Transfer time: " << shared_transfer_time << " ms\n";
    std::cout << "  Total time:    " << (shared_kernel_time + shared_transfer_time) << " ms\n";
    std::cout << "  Speedup:       " << cpu_time / (shared_kernel_time + shared_transfer_time) << "x\n";
    std::cout << "  Differences:   " << diff_shared << " pixels\n\n";
    
    std::cout << "Improvement (naive → shared): " 
              << naive_kernel_time / shared_kernel_time << "x faster\n";
    
    std::cout << "\nOutputs saved to data/output/\n";
    
    stbi_image_free(img);
    delete[] output_cpu;
    delete[] output_gpu_naive;
    delete[] output_gpu_shared;
    
    return 0;
}