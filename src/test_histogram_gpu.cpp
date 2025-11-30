#include <iostream>
#include <chrono>
#include <cmath>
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
    
    // Prepare output buffers
    unsigned char* output_cpu = new unsigned char[width * height];
    unsigned char* output_gpu = new unsigned char[width * height];
    
    // CPU version
    auto start_cpu = std::chrono::high_resolution_clock::now();
    histogram_equalization_cpu(img, output_cpu, width, height);
    auto end_cpu = std::chrono::high_resolution_clock::now();
    float cpu_time = std::chrono::duration<float, std::milli>(end_cpu - start_cpu).count();
    
    // GPU version
    float gpu_time = 0.0f;
    histogram_equalization_gpu(img, output_gpu, width, height, &gpu_time);
    
    // Save results
    stbi_write_jpg("data/output/histogram_cpu.jpg", width, height, 1, output_cpu, 95);
    stbi_write_jpg("data/output/histogram_gpu.jpg", width, height, 1, output_gpu, 95);
    
    // Compare results
    int diff_count = 0;
    for (int i = 0; i < width * height; i++) {
        if (abs(output_cpu[i] - output_gpu[i]) > 1) {
            diff_count++;
        }
    }
    
    // Results
    std::cout << "\n=== HISTOGRAM EQUALIZATION RESULTS ===\n";
    std::cout << "CPU time:    " << cpu_time << " ms\n";
    std::cout << "GPU time:    " << gpu_time << " ms\n";
    std::cout << "Speedup:     " << cpu_time / gpu_time << "x\n";
    std::cout << "Differences: " << diff_count << " pixels (±1 tolerance)\n";
    std::cout << "Outputs saved to data/output/\n";
    
    // Cleanup
    stbi_image_free(img);
    delete[] output_cpu;
    delete[] output_gpu;
    
    return 0;
}