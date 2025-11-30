#include <iostream>
#include <cuda_runtime.h>
#include "kernels.cuh"
#include "occupancy.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

void testGrayscaleOccupancy(dim3 blockSize, dim3 gridSize, int width, int height) {
    // This is a wrapper - actual test happens in main
}

int main() {
    // Load test image
    int width, height, channels;
    unsigned char* img = stbi_load("data/input/test.jpg", &width, &height, &channels, 0);
    
    if (!img) {
        std::cerr << "Failed to load image!" << std::endl;
        return 1;
    }
    
    std::cout << "\n╔═══════════════════════════════════════════════════════╗\n";
    std::cout << "║         GPU OCCUPANCY OPTIMIZATION ANALYSIS          ║\n";
    std::cout << "╚═══════════════════════════════════════════════════════╝\n";
    std::cout << "\nImage: " << width << "×" << height << " pixels\n";
    
    OccupancyAnalyzer::printDeviceInfo();
    
    // Test different block sizes
    std::vector<dim3> blockSizes = {
        dim3(8, 8),
        dim3(16, 16),
        dim3(32, 32),
        dim3(16, 32),
        dim3(32, 16)
    };
    
    std::vector<OccupancyResult> results;
    
    size_t inputSize = width * height * channels;
    size_t outputSize = width * height;
    
    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, inputSize);
    cudaMalloc(&d_output, outputSize);
    cudaMemcpy(d_input, img, inputSize, cudaMemcpyHostToDevice);
    
    std::cout << "Testing Grayscale Kernel with different block sizes...\n\n";
    
    for (const auto& blockSize : blockSizes) {
        dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                      (height + blockSize.y - 1) / blockSize.y);
        
        // Warmup
        grayscaleKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height);
        cudaDeviceSynchronize();
        
        // Timed run
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start);
        for (int i = 0; i < 10; i++) {
            grayscaleKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float time_ms = 0;
        cudaEventElapsedTime(&time_ms, start, stop);
        time_ms /= 10.0f;  // Average
        
        // Calculate bandwidth
        float bytes = (inputSize + outputSize) / (1024.0f * 1024.0f * 1024.0f);  // GB
        float bandwidth = bytes / (time_ms / 1000.0f);  // GB/s
        
        OccupancyResult result;
        result.blockSize = blockSize;
        result.occupancy = OccupancyAnalyzer::calculateOccupancy(blockSize);
        result.time_ms = time_ms;
        result.bandwidth_GBps = bandwidth;
        
        results.push_back(result);
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    
    OccupancyAnalyzer::printResults(results, "Grayscale Conversion");
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    stbi_image_free(img);
    
    return 0;
}