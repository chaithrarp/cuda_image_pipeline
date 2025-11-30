#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#include "kernels.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

int main() {
    // Load image
    int width, height, channels;
    unsigned char* img = stbi_load("data/input/test.jpg", &width, &height, &channels, 0);
    
    if (!img) {
        std::cerr << "Failed to load image!" << std::endl;
        return 1;
    }
    
    std::cout << "=== GPU IMAGE PROCESSING PIPELINE ===\n";
    std::cout << "Image: " << width << "×" << height << " (" << channels << " channels)\n";
    std::cout << "Pipeline: Grayscale → Histogram Eq → Blur → Edge Detection\n\n";
    
    size_t inputSize = width * height * channels * sizeof(unsigned char);
    size_t outputSize = width * height * sizeof(unsigned char);
    
    // Allocate GPU memory
    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, inputSize);
    cudaMalloc(&d_output, outputSize);
    
    // Allocate CPU output
    unsigned char* output = new unsigned char[width * height];
    
    // === TIMING START ===
    auto total_start = std::chrono::high_resolution_clock::now();
    
    // H2D transfer
    auto h2d_start = std::chrono::high_resolution_clock::now();
    cudaMemcpy(d_input, img, inputSize, cudaMemcpyHostToDevice);
    auto h2d_end = std::chrono::high_resolution_clock::now();
    
    // GPU Pipeline (all stages)
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    imageProcessingPipeline(d_input, d_output, width, height, channels);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float pipeline_time = 0;
    cudaEventElapsedTime(&pipeline_time, start, stop);
    
    // D2H transfer
    auto d2h_start = std::chrono::high_resolution_clock::now();
    cudaMemcpy(output, d_output, outputSize, cudaMemcpyDeviceToHost);
    auto d2h_end = std::chrono::high_resolution_clock::now();
    
    auto total_end = std::chrono::high_resolution_clock::now();
    // === TIMING END ===
    
    // Calculate times
    double h2d_time = std::chrono::duration<double, std::milli>(h2d_end - h2d_start).count();
    double d2h_time = std::chrono::duration<double, std::milli>(d2h_end - d2h_start).count();
    double total_time = std::chrono::duration<double, std::milli>(total_end - total_start).count();
    
    // Save output
    stbi_write_jpg("data/output/pipeline_output.jpg", width, height, 1, output, 95);
    
    // Print results
    std::cout << "=== PIPELINE PERFORMANCE ===\n";
    std::cout << "H2D Transfer:     " << h2d_time << " ms (" << (inputSize / 1024.0 / 1024.0) << " MB)\n";
    std::cout << "GPU Pipeline:     " << pipeline_time << " ms\n";
    std::cout << "  ├─ Grayscale\n";
    std::cout << "  ├─ Histogram Eq\n";
    std::cout << "  ├─ Gaussian Blur\n";
    std::cout << "  └─ Edge Detection\n";
    std::cout << "D2H Transfer:     " << d2h_time << " ms (" << (outputSize / 1024.0 / 1024.0) << " MB)\n";
    std::cout << "Total Time:       " << total_time << " ms\n";
    std::cout << "\n✓ Output saved: data/output/pipeline_output.jpg\n";
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    stbi_image_free(img);
    delete[] output;
    
    return 0;
}