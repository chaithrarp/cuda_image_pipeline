#include <iostream>
#include <chrono>
#include <vector>
#include <numeric>
#include <cmath>
#include <cuda_runtime.h>

// Only include headers, NO defines
#include "stb_image.h"
#include "stb_image_write.h"

#include "kernels.cuh"

using namespace std;
using namespace chrono;

// Calculate mean and standard deviation
pair<float, float> calculateStats(const vector<float>& times) {
    float mean = accumulate(times.begin(), times.end(), 0.0f) / times.size();
    float variance = 0.0f;
    for (float t : times) {
        variance += (t - mean) * (t - mean);
    }
    float stddev = sqrt(variance / times.size());
    return {mean, stddev};
}

int main() {
    cout << "\n=== GPU Grayscale Conversion Test ===\n\n";
    
    // Load image
    int width, height, channels;
    unsigned char* img = stbi_load("data/input/test.jpg", &width, &height, &channels, 3);
    
    if (!img) {
        cerr << "Error: Could not load image!\n";
        return 1;
    }
    
    cout << "Image loaded: " << width << "x" << height << " (" << channels << " channels)\n";
    cout << "Total pixels: " << width * height << "\n\n";
    
    // Allocate host output
    size_t input_size = width * height * 3;
    size_t output_size = width * height;
    unsigned char* h_output = new unsigned char[output_size];
    
    // Allocate device memory
    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, input_size);
    cudaMalloc(&d_output, output_size);
    
    // Vectors to store timing results
    vector<float> h2d_times, kernel_times, d2h_times, total_times;
    
    cout << "Running 5 iterations...\n\n";
    
    // Run 5 iterations
    for (int i = 0; i < 5; i++) {
        cout << "Run " << (i+1) << "/5: ";
        
        auto total_start = high_resolution_clock::now();
        
        // 1. Host to Device transfer
        auto h2d_start = high_resolution_clock::now();
        cudaMemcpy(d_input, img, input_size, cudaMemcpyHostToDevice);
        auto h2d_end = high_resolution_clock::now();
        float h2d_time = duration<float, milli>(h2d_end - h2d_start).count();
        
        // 2. Kernel execution
        float kernel_time = 0;
        launchGrayscaleKernel(d_input, d_output, width, height, &kernel_time);
        
        // 3. Device to Host transfer
        auto d2h_start = high_resolution_clock::now();
        cudaMemcpy(h_output, d_output, output_size, cudaMemcpyDeviceToHost);
        auto d2h_end = high_resolution_clock::now();
        float d2h_time = duration<float, milli>(d2h_end - d2h_start).count();
        
        auto total_end = high_resolution_clock::now();
        float total_time = duration<float, milli>(total_end - total_start).count();
        
        // Store results
        h2d_times.push_back(h2d_time);
        kernel_times.push_back(kernel_time);
        d2h_times.push_back(d2h_time);
        total_times.push_back(total_time);
        
        cout << "Total: " << total_time << " ms\n";
    }
    
    // Calculate statistics
    auto [h2d_mean, h2d_std] = calculateStats(h2d_times);
    auto [kernel_mean, kernel_std] = calculateStats(kernel_times);
    auto [d2h_mean, d2h_std] = calculateStats(d2h_times);
    auto [total_mean, total_std] = calculateStats(total_times);
    
    // Print results
    cout << "\n┌─────────────────────────────────────────────┐\n";
    cout << "│         GPU PERFORMANCE BREAKDOWN           │\n";
    cout << "├─────────────────────────────────────────────┤\n";
    printf("│ H2D Transfer:    %6.2f ± %.2f ms          │\n", h2d_mean, h2d_std);
    printf("│ Kernel Time:     %6.2f ± %.2f ms          │\n", kernel_mean, kernel_std);
    printf("│ D2H Transfer:    %6.2f ± %.2f ms          │\n", d2h_mean, d2h_std);
    printf("│ ─────────────────────────────────────────── │\n");
    printf("│ TOTAL TIME:      %6.2f ± %.2f ms          │\n", total_mean, total_std);
    cout << "└─────────────────────────────────────────────┘\n\n";
    
    // Calculate bandwidth
    float total_bytes = (input_size + output_size) / (1024.0f * 1024.0f); // MB
    float bandwidth = total_bytes / (total_mean / 1000.0f); // MB/s
    
    cout << "Data transferred: " << total_bytes << " MB\n";
    cout << "Effective bandwidth: " << bandwidth << " MB/s\n\n";
    
    // Save output
    stbi_write_jpg("data/output/grayscale_gpu.jpg", width, height, 1, h_output, 95);
    cout << "✓ Output saved: data/output/grayscale_gpu.jpg\n\n";
    
    // Cleanup
    delete[] h_output;
    stbi_image_free(img);
    cudaFree(d_input);
    cudaFree(d_output);
    
    cout << "Step 6 complete! ✓\n\n";
    
    return 0;
}