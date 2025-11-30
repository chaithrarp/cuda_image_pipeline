#include <iostream>
#include <iomanip>
#include <cuda_runtime.h>
#include "kernels.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

void printMemoryUsage(const char* stage) {
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    size_t used_mem = total_mem - free_mem;
    
    std::cout << "  [" << stage << "] GPU Memory: " 
              << (used_mem / 1024.0 / 1024.0) << " MB used / "
              << (total_mem / 1024.0 / 1024.0) << " MB total\n";
}

int main() {
    // Load image
    int width, height, channels;
    unsigned char* img = stbi_load("data/input/test.jpg", &width, &height, &channels, 0);
    
    if (!img) {
        std::cerr << "Failed to load image!" << std::endl;
        return 1;
    }
    
    std::cout << "\n=== GPU IMAGE PROCESSING PIPELINE - DETAILED ===\n";
    std::cout << "Image: " << width << "×" << height << " (" << channels << " channels)\n";
    std::cout << "Image size: " << (width * height * channels / 1024.0 / 1024.0) << " MB\n\n";
    
    size_t inputSize = width * height * channels * sizeof(unsigned char);
    size_t outputSize = width * height * sizeof(unsigned char);
    
    // Allocate GPU memory
    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, inputSize);
    cudaMalloc(&d_output, outputSize);
    
    printMemoryUsage("After allocation");
    
    // Allocate CPU output
    unsigned char* output = new unsigned char[width * height];
    
    // Create events for timing each stage
    cudaEvent_t start, stop;
    cudaEvent_t stage_start[4], stage_stop[4];
    
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    for (int i = 0; i < 4; i++) {
        cudaEventCreate(&stage_start[i]);
        cudaEventCreate(&stage_stop[i]);
    }
    
    // === H2D Transfer ===
    std::cout << "Stage 0: H2D Transfer...\n";
    cudaEventRecord(start);
    cudaMemcpy(d_input, img, inputSize, cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float h2d_time = 0;
    cudaEventElapsedTime(&h2d_time, start, stop);
    std::cout << "  ✓ Time: " << h2d_time << " ms\n";
    
    // === Allocate intermediate buffers ===
    unsigned char *d_grayscale, *d_equalized, *d_blurred;
    size_t graySize = width * height * sizeof(unsigned char);
    
    cudaMalloc(&d_grayscale, graySize);
    cudaMalloc(&d_equalized, graySize);
    cudaMalloc(&d_blurred, graySize);
    
    printMemoryUsage("After intermediate buffers");
    
    // === Stage 1: Grayscale ===
    std::cout << "\nStage 1: Grayscale Conversion...\n";
    cudaEventRecord(stage_start[0]);
    
    if (channels == 3) {
        dim3 blockSize(32, 32);
        dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                      (height + blockSize.y - 1) / blockSize.y);
        grayscaleKernel<<<gridSize, blockSize>>>(d_input, d_grayscale, width, height);
    } else {
        cudaMemcpy(d_grayscale, d_input, graySize, cudaMemcpyDeviceToDevice);
    }
    
    cudaEventRecord(stage_stop[0]);
    cudaEventSynchronize(stage_stop[0]);
    
    float stage_time[4];
    cudaEventElapsedTime(&stage_time[0], stage_start[0], stage_stop[0]);
    std::cout << "  ✓ Time: " << stage_time[0] << " ms\n";
    printMemoryUsage("After grayscale");
    
    // === Stage 2: Histogram Equalization ===
    std::cout << "\nStage 2: Histogram Equalization...\n";
    cudaEventRecord(stage_start[1]);
    histogramEqualizationGPU(d_grayscale, d_equalized, width, height);
    cudaEventRecord(stage_stop[1]);
    cudaEventSynchronize(stage_stop[1]);
    
    cudaEventElapsedTime(&stage_time[1], stage_start[1], stage_stop[1]);
    std::cout << "  ✓ Time: " << stage_time[1] << " ms\n";
    printMemoryUsage("After histogram eq");
    
    // === Stage 3: Gaussian Blur ===
    std::cout << "\nStage 3: Gaussian Blur...\n";
    cudaEventRecord(stage_start[2]);
    gaussianBlurGPU(d_equalized, d_blurred, width, height);
    cudaEventRecord(stage_stop[2]);
    cudaEventSynchronize(stage_stop[2]);
    
    cudaEventElapsedTime(&stage_time[2], stage_start[2], stage_stop[2]);
    std::cout << "  ✓ Time: " << stage_time[2] << " ms\n";
    printMemoryUsage("After blur");
    
    // === Stage 4: Edge Detection ===
    std::cout << "\nStage 4: Edge Detection (Sobel)...\n";
    cudaEventRecord(stage_start[3]);
    sobelGPU(d_blurred, d_output, width, height);
    cudaEventRecord(stage_stop[3]);
    cudaEventSynchronize(stage_stop[3]);
    
    cudaEventElapsedTime(&stage_time[3], stage_start[3], stage_stop[3]);
    std::cout << "  ✓ Time: " << stage_time[3] << " ms\n";
    printMemoryUsage("After edge detection");
    
    // === D2H Transfer ===
    std::cout << "\nStage 5: D2H Transfer...\n";
    cudaEventRecord(start);
    cudaMemcpy(output, d_output, outputSize, cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float d2h_time = 0;
    cudaEventElapsedTime(&d2h_time, start, stop);
    std::cout << "  ✓ Time: " << d2h_time << " ms\n\n";
    
    // === Summary Table ===
    float total_gpu = stage_time[0] + stage_time[1] + stage_time[2] + stage_time[3];
    float total_with_transfer = h2d_time + total_gpu + d2h_time;
    
    std::cout << "╔════════════════════════════════════════════════════╗\n";
    std::cout << "║           PIPELINE PERFORMANCE SUMMARY            ║\n";
    std::cout << "╠════════════════════════════════════════════════════╣\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "║ H2D Transfer         │ " << std::setw(8) << h2d_time << " ms │ " 
              << std::setw(5) << (h2d_time/total_with_transfer*100) << "% ║\n";
    std::cout << "║ Grayscale            │ " << std::setw(8) << stage_time[0] << " ms │ " 
              << std::setw(5) << (stage_time[0]/total_with_transfer*100) << "% ║\n";
    std::cout << "║ Histogram Eq         │ " << std::setw(8) << stage_time[1] << " ms │ " 
              << std::setw(5) << (stage_time[1]/total_with_transfer*100) << "% ║\n";
    std::cout << "║ Gaussian Blur        │ " << std::setw(8) << stage_time[2] << " ms │ " 
              << std::setw(5) << (stage_time[2]/total_with_transfer*100) << "% ║\n";
    std::cout << "║ Edge Detection       │ " << std::setw(8) << stage_time[3] << " ms │ " 
              << std::setw(5) << (stage_time[3]/total_with_transfer*100) << "% ║\n";
    std::cout << "║ D2H Transfer         │ " << std::setw(8) << d2h_time << " ms │ " 
              << std::setw(5) << (d2h_time/total_with_transfer*100) << "% ║\n";
    std::cout << "╠════════════════════════════════════════════════════╣\n";
    std::cout << "║ Total GPU Processing │ " << std::setw(8) << total_gpu << " ms │       ║\n";
    std::cout << "║ Total (with xfer)    │ " << std::setw(8) << total_with_transfer << " ms │       ║\n";
    std::cout << "╚════════════════════════════════════════════════════╝\n\n";
    
    // Save output
    stbi_write_jpg("data/output/pipeline_detailed.jpg", width, height, 1, output, 95);
    std::cout << "✓ Output saved: data/output/pipeline_detailed.jpg\n";
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_grayscale);
    cudaFree(d_equalized);
    cudaFree(d_blurred);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    for (int i = 0; i < 4; i++) {
        cudaEventDestroy(stage_start[i]);
        cudaEventDestroy(stage_stop[i]);
    }
    
    stbi_image_free(img);
    delete[] output;
    
    return 0;
}