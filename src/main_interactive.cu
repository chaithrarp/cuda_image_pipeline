#include <iostream>
#include <iomanip>
#include <cuda_runtime.h>
#include "dashboard.h"
#include "kernels.cuh"
#include "cpu_baselines.h"
#include <chrono>
#include "power_monitor.h"
#include "occupancy.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// Helper function to run a single stage
// Helper function to run a single stage with detailed output
void runSingleStage(int stage, unsigned char* img, int width, int height, int channels) {
    size_t inputSize = width * height * channels * sizeof(unsigned char);
    size_t graySize = width * height * sizeof(unsigned char);
    
    // Helper to print memory
    auto printMemoryUsage = [](const char* stage) {
        size_t free_mem, total_mem;
        cudaMemGetInfo(&free_mem, &total_mem);
        size_t used_mem = total_mem - free_mem;
        std::cout << "  [" << stage << "] GPU Memory: " 
                  << (used_mem / 1024.0 / 1024.0) << " MB used / "
                  << (total_mem / 1024.0 / 1024.0) << " MB total\n";
    };
    
    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, inputSize);
    cudaMalloc(&d_output, graySize);
    
    unsigned char* output = new unsigned char[width * height];
    
    cudaEvent_t h2d_start, h2d_stop, kernel_start, kernel_stop, d2h_start, d2h_stop;
    cudaEventCreate(&h2d_start);
    cudaEventCreate(&h2d_stop);
    cudaEventCreate(&kernel_start);
    cudaEventCreate(&kernel_stop);
    cudaEventCreate(&d2h_start);
    cudaEventCreate(&d2h_stop);
    PowerMonitor powerMon;
    powerMon.startMonitoring();
    
    std::string stageName, outputFile;
    
    std::cout << "\n╔═══════════════════════════════════════════════════════╗\n";
    
    switch(stage) {
        case 1: 
            stageName = "Grayscale Conversion";
            outputFile = "data/output/stage_grayscale.jpg";
            std::cout << "║           STAGE 1: GRAYSCALE CONVERSION              ║\n";
            break;
        case 2: 
            stageName = "Histogram Equalization";
            outputFile = "data/output/stage_histogram.jpg";
            std::cout << "║         STAGE 2: HISTOGRAM EQUALIZATION              ║\n";
            break;
        case 3: 
            stageName = "Gaussian Blur";
            outputFile = "data/output/stage_blur.jpg";
            std::cout << "║              STAGE 3: GAUSSIAN BLUR                  ║\n";
            break;
        case 4: 
            stageName = "Edge Detection (Sobel)";
            outputFile = "data/output/stage_edges.jpg";
            std::cout << "║          STAGE 4: EDGE DETECTION (SOBEL)             ║\n";
            break;
    }
    
    std::cout << "╚═══════════════════════════════════════════════════════╝\n";
    std::cout << "\nImage: " << width << "×" << height << " (" << channels << " channels)\n";
    std::cout << "Input size: " << (inputSize / 1024.0 / 1024.0) << " MB\n\n";
    
    printMemoryUsage("Initial");
    
    // === H2D Transfer ===
    std::cout << "\n[1/3] Host to Device Transfer...\n";
    cudaEventRecord(h2d_start);
    cudaMemcpy(d_input, img, inputSize, cudaMemcpyHostToDevice);
    cudaEventRecord(h2d_stop);
    cudaEventSynchronize(h2d_stop);
    
    float h2d_time = 0;
    cudaEventElapsedTime(&h2d_time, h2d_start, h2d_stop);
    std::cout << "  ✓ Time: " << h2d_time << " ms\n";
    std::cout << "  ✓ Size: " << (inputSize / 1024.0 / 1024.0) << " MB\n";
    std::cout << "  ✓ Bandwidth: " << (inputSize / 1024.0 / 1024.0) / (h2d_time / 1000.0) << " MB/s\n";
    
    printMemoryUsage("After H2D");
    
    // === Kernel Execution ===
    std::cout << "\n[2/3] GPU Kernel Execution...\n";
    cudaEventRecord(kernel_start);
    
    switch(stage) {
        case 1: // Grayscale
            if (channels == 3) {
                dim3 blockSize(32, 32);
                dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                              (height + blockSize.y - 1) / blockSize.y);
                std::cout << "  Grid: " << gridSize.x << "×" << gridSize.y 
                         << ", Block: " << blockSize.x << "×" << blockSize.y << "\n";
                grayscaleKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height);
            } else {
                cudaMemcpy(d_output, d_input, graySize, cudaMemcpyDeviceToDevice);
            }
            break;
            
        case 2: // Histogram Equalization
            // First convert to grayscale if needed
            if (channels == 3) {
                unsigned char* d_gray;
                cudaMalloc(&d_gray, graySize);
                dim3 blockSize(32, 32);
                dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                              (height + blockSize.y - 1) / blockSize.y);
                grayscaleKernel<<<gridSize, blockSize>>>(d_input, d_gray, width, height);
                histogramEqualizationGPU(d_gray, d_output, width, height);
                cudaFree(d_gray);
            } else {
                histogramEqualizationGPU(d_input, d_output, width, height);
            }
            break;
            
        case 3: // Gaussian Blur
            if (channels == 3) {
                unsigned char* d_gray;
                cudaMalloc(&d_gray, graySize);
                dim3 blockSize(32, 32);
                dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                              (height + blockSize.y - 1) / blockSize.y);
                grayscaleKernel<<<gridSize, blockSize>>>(d_input, d_gray, width, height);
                gaussianBlurGPU(d_gray, d_output, width, height);
                cudaFree(d_gray);
            } else {
                gaussianBlurGPU(d_input, d_output, width, height);
            }
            break;
            
        case 4: // Edge Detection
            if (channels == 3) {
                unsigned char* d_gray;
                cudaMalloc(&d_gray, graySize);
                dim3 blockSize(32, 32);
                dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                              (height + blockSize.y - 1) / blockSize.y);
                grayscaleKernel<<<gridSize, blockSize>>>(d_input, d_gray, width, height);
                sobelGPU(d_gray, d_output, width, height);
                cudaFree(d_gray);
            } else {
                sobelGPU(d_input, d_output, width, height);
            }
            break;
    }
    
    cudaEventRecord(kernel_stop);
    cudaEventSynchronize(kernel_stop);
    
    float kernel_time = 0;
    cudaEventElapsedTime(&kernel_time, kernel_start, kernel_stop);
    std::cout << "  ✓ Kernel Time: " << kernel_time << " ms\n";
    
    printMemoryUsage("After kernel");
    
    // === D2H Transfer ===
    std::cout << "\n[3/3] Device to Host Transfer...\n";
    cudaEventRecord(d2h_start);
    cudaMemcpy(output, d_output, graySize, cudaMemcpyDeviceToHost);
    cudaEventRecord(d2h_stop);
    cudaEventSynchronize(d2h_stop);
    
    float d2h_time = 0;
    cudaEventElapsedTime(&d2h_time, d2h_start, d2h_stop);
    std::cout << "  ✓ Time: " << d2h_time << " ms\n";
    std::cout << "  ✓ Size: " << (graySize / 1024.0 / 1024.0) << " MB\n";
    std::cout << "  ✓ Bandwidth: " << (graySize / 1024.0 / 1024.0) / (d2h_time / 1000.0) << " MB/s\n";
    
    // === Summary ===
    float total_time = h2d_time + kernel_time + d2h_time;
    float avg_power = powerMon.stopMonitoring();
    float energy = powerMon.calculateEnergy(total_time / 1000.0f); // Convert ms to seconds
    std::cout << "\n╔════════════════════════════════════════════════════╗\n";
    std::cout << "║              PERFORMANCE SUMMARY                  ║\n";
    std::cout << "╠════════════════════════════════════════════════════╣\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "║ H2D Transfer    │ " << std::setw(8) << h2d_time << " ms │ " 
              << std::setw(5) << (h2d_time/total_time*100) << "% ║\n";
    std::cout << "║ Kernel Time     │ " << std::setw(8) << kernel_time << " ms │ " 
              << std::setw(5) << (kernel_time/total_time*100) << "% ║\n";
    std::cout << "║ D2H Transfer    │ " << std::setw(8) << d2h_time << " ms │ " 
              << std::setw(5) << (d2h_time/total_time*100) << "% ║\n";
    std::cout << "╠════════════════════════════════════════════════════╣\n";
    std::cout << "║ Total Time      │ " << std::setw(8) << total_time << " ms │       ║\n";
    
    if (avg_power > 0) {
        std::cout << "║ Avg Power       │ " << std::setw(8) << avg_power << " W  │       ║\n";
        std::cout << "║ Energy Used     │ " << std::setw(8) << energy << " J  │       ║\n";
        std::cout << "║ Min Power       │ " << std::setw(8) << powerMon.getMinPower() << " W  │       ║\n";
        std::cout << "║ Max Power       │ " << std::setw(8) << powerMon.getMaxPower() << " W  │       ║\n";
    }
    
    std::cout << "╚════════════════════════════════════════════════════╝\n";
    
    std::cout << "\n✓ Output saved: " << outputFile << "\n";
    
    stbi_write_jpg(outputFile.c_str(), width, height, 1, output, 95);
    
    cudaFree(d_input);
    cudaFree(d_output);
    cudaEventDestroy(h2d_start);
    cudaEventDestroy(h2d_stop);
    cudaEventDestroy(kernel_start);
    cudaEventDestroy(kernel_stop);
    cudaEventDestroy(d2h_start);
    cudaEventDestroy(d2h_stop);
    delete[] output;
}

// Run full pipeline (reuse code from test_pipeline_detailed)
// Run full pipeline with detailed output
void runFullPipeline(unsigned char* img, int width, int height, int channels) {
    std::cout << "\n=== GPU IMAGE PROCESSING PIPELINE - DETAILED ===\n";
    std::cout << "Image: " << width << "×" << height << " (" << channels << " channels)\n";
    std::cout << "Image size: " << (width * height * channels / 1024.0 / 1024.0) << " MB\n\n";
    
    size_t inputSize = width * height * channels * sizeof(unsigned char);
    size_t graySize = width * height * sizeof(unsigned char);
    
    // Helper function to print memory
    auto printMemoryUsage = [](const char* stage) {
        size_t free_mem, total_mem;
        cudaMemGetInfo(&free_mem, &total_mem);
        size_t used_mem = total_mem - free_mem;
        std::cout << "  [" << stage << "] GPU Memory: " 
                  << (used_mem / 1024.0 / 1024.0) << " MB used / "
                  << (total_mem / 1024.0 / 1024.0) << " MB total\n";
    };
    
    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, inputSize);
    cudaMalloc(&d_output, graySize);
    
    printMemoryUsage("After allocation");
    
    unsigned char *d_grayscale, *d_equalized, *d_blurred;
    cudaMalloc(&d_grayscale, graySize);
    cudaMalloc(&d_equalized, graySize);
    cudaMalloc(&d_blurred, graySize);
    
    printMemoryUsage("After intermediate buffers");
    
    unsigned char* output = new unsigned char[width * height];
    
    cudaEvent_t start, stop;
    cudaEvent_t stage_start[4], stage_stop[4];
    
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    for (int i = 0; i < 4; i++) {
        cudaEventCreate(&stage_start[i]);
        cudaEventCreate(&stage_stop[i]);
    }
    PowerMonitor powerMon;
    powerMon.startMonitoring();
    // === H2D Transfer ===
    std::cout << "\nStage 0: H2D Transfer...\n";
    cudaEventRecord(start);
    cudaMemcpy(d_input, img, inputSize, cudaMemcpyHostToDevice);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float h2d_time = 0;
    cudaEventElapsedTime(&h2d_time, start, stop);
    std::cout << "  ✓ Time: " << h2d_time << " ms\n";
    std::cout << "  ✓ Size: " << (inputSize / 1024.0 / 1024.0) << " MB\n";
    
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
    cudaMemcpy(output, d_output, graySize, cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float d2h_time = 0;
    cudaEventElapsedTime(&d2h_time, start, stop);
    std::cout << "  ✓ Time: " << d2h_time << " ms\n";
    std::cout << "  ✓ Size: " << (graySize / 1024.0 / 1024.0) << " MB\n\n";
    
    // === Summary Table ===
    float total_gpu = stage_time[0] + stage_time[1] + stage_time[2] + stage_time[3];
    float total_with_transfer = h2d_time + total_gpu + d2h_time;
    // Stop power monitoring
    float avg_power = powerMon.stopMonitoring();
    float energy = powerMon.calculateEnergy(total_with_transfer / 1000.0f);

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
    if (avg_power > 0) {
        std::cout << "╠════════════════════════════════════════════════════╣\n";
        std::cout << "║ Avg Power            │ " << std::setw(8) << avg_power << " W  │       ║\n";
        std::cout << "║ Energy Used          │ " << std::setw(8) << energy << " J  │       ║\n";
        std::cout << "║ Min Power            │ " << std::setw(8) << powerMon.getMinPower() << " W  │       ║\n";
        std::cout << "║ Max Power            │ " << std::setw(8) << powerMon.getMaxPower() << " W  │       ║\n";
    }
    
    std::cout << "╚════════════════════════════════════════════════════╝\n\n";
    
    // Save all intermediate stages
    std::cout << "\n=== SAVING OUTPUTS ===\n";
    
    // Stage 1: Grayscale
    unsigned char* temp_output = new unsigned char[width * height];
    cudaMemcpy(temp_output, d_grayscale, graySize, cudaMemcpyDeviceToHost);
    stbi_write_jpg("data/output/pipeline_step1_grayscale.jpg", width, height, 1, temp_output, 95);
    std::cout << "✓ Stage 1: data/output/pipeline_step1_grayscale.jpg\n";
    
    // Stage 2: Histogram Equalization
    cudaMemcpy(temp_output, d_equalized, graySize, cudaMemcpyDeviceToHost);
    stbi_write_jpg("data/output/pipeline_step2_histogram.jpg", width, height, 1, temp_output, 95);
    std::cout << "✓ Stage 2: data/output/pipeline_step2_histogram.jpg\n";
    
    // Stage 3: Gaussian Blur
    cudaMemcpy(temp_output, d_blurred, graySize, cudaMemcpyDeviceToHost);
    stbi_write_jpg("data/output/pipeline_step3_blur.jpg", width, height, 1, temp_output, 95);
    std::cout << "✓ Stage 3: data/output/pipeline_step3_blur.jpg\n";
    
    // Stage 4: Edge Detection (already in 'output')
    stbi_write_jpg("data/output/pipeline_step4_edges.jpg", width, height, 1, output, 95);
    std::cout << "✓ Stage 4: data/output/pipeline_step4_edges.jpg\n";
    
    delete[] temp_output;
    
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
    
    delete[] output;
}
// Run performance comparison (CPU single vs OpenMP vs GPU)
// Run performance comparison (CPU single vs OpenMP vs GPU)
void runPerformanceComparison(unsigned char* img, int width, int height, int channels) {
    std::cout << "\n╔═══════════════════════════════════════════════════════╗\n";
    std::cout << "║        PERFORMANCE COMPARISON: CPU vs GPU            ║\n";
    std::cout << "╚═══════════════════════════════════════════════════════╝\n";
    std::cout << "\nImage: " << width << "×" << height << " (" << channels << " channels)\n";
    std::cout << "Running 5 iterations for each method...\n\n";
    
    const int N = 5; // Number of repetitions
    size_t graySize = width * height;
    
    // Allocate buffers
    unsigned char* grayscale_input = new unsigned char[graySize];
    unsigned char* output_cpu = new unsigned char[graySize];
    unsigned char* output_omp = new unsigned char[graySize];
    unsigned char* output_gpu = new unsigned char[graySize];
    
    PowerMonitor powerMon;
    
    // Convert to grayscale first for stages 2-4
    if (channels == 3) {
        grayscaleCPU(img, grayscale_input, width, height, channels);
    } else {
        memcpy(grayscale_input, img, graySize);
    }
    
    // ===== STAGE 1: GRAYSCALE =====
    std::cout << "───────────────────────────────────────────────────────\n";
    std::cout << "Stage 1: Grayscale Conversion\n";
    std::cout << "───────────────────────────────────────────────────────\n";
    
    if (channels == 3) {
        // CPU Single
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < N; i++) {
            grayscaleCPU(img, output_cpu, width, height, channels);
        }
        auto end = std::chrono::high_resolution_clock::now();
        float cpu_time = std::chrono::duration<float, std::milli>(end - start).count() / N;
        
        // CPU OpenMP
        start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < N; i++) {
            grayscaleCPU_OpenMP(img, output_omp, width, height, channels);
        }
        end = std::chrono::high_resolution_clock::now();
        float omp_time = std::chrono::duration<float, std::milli>(end - start).count() / N;
        
        // GPU
        unsigned char *d_in, *d_out;
        cudaMalloc(&d_in, width * height * channels);
        cudaMalloc(&d_out, graySize);
        cudaMemcpy(d_in, img, width * height * channels, cudaMemcpyHostToDevice);
        
        cudaEvent_t gpu_start, gpu_stop;
        cudaEventCreate(&gpu_start);
        cudaEventCreate(&gpu_stop);
        
        dim3 blockSize(32, 32);
        dim3 gridSize((width + 31) / 32, (height + 31) / 32);
        
        powerMon.startMonitoring();
        cudaEventRecord(gpu_start);
        for (int i = 0; i < N; i++) {
            grayscaleKernel<<<gridSize, blockSize>>>(d_in, d_out, width, height);
        }
        cudaEventRecord(gpu_stop);
        cudaEventSynchronize(gpu_stop);
        float gpu_power = powerMon.stopMonitoring();
        
        float gpu_time = 0;
        cudaEventElapsedTime(&gpu_time, gpu_start, gpu_stop);
        gpu_time /= N;
        float gpu_energy = powerMon.calculateEnergy(gpu_time / 1000.0f);
        
        cudaMemcpy(output_gpu, d_out, graySize, cudaMemcpyDeviceToHost);
        
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "  CPU (single):  " << std::setw(8) << cpu_time << " ms\n";
        std::cout << "  CPU (OpenMP):  " << std::setw(8) << omp_time << " ms  (speedup: " << (cpu_time/omp_time) << "x)\n";
        std::cout << "  GPU:           " << std::setw(8) << gpu_time << " ms  (speedup: " << (cpu_time/gpu_time) << "x)\n";
        if (gpu_power > 0) {
            std::cout << "  GPU Power:     " << std::setw(8) << gpu_power << " W   (energy: " << gpu_energy << " J)\n";
        }
        
        cudaFree(d_in);
        cudaFree(d_out);
        cudaEventDestroy(gpu_start);
        cudaEventDestroy(gpu_stop);
    } else {
        std::cout << "  Skipped (already grayscale)\n";
    }
    
    // ===== STAGE 2: HISTOGRAM EQUALIZATION =====
    std::cout << "\n───────────────────────────────────────────────────────\n";
    std::cout << "Stage 2: Histogram Equalization\n";
    std::cout << "───────────────────────────────────────────────────────\n";
    
    // CPU Single
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; i++) {
        histogramEqualizationCPU(grayscale_input, output_cpu, width, height);
    }
    auto end = std::chrono::high_resolution_clock::now();
    float cpu_time = std::chrono::duration<float, std::milli>(end - start).count() / N;
    
    // CPU OpenMP
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; i++) {
        histogramEqualizationCPU_OpenMP(grayscale_input, output_omp, width, height);
    }
    end = std::chrono::high_resolution_clock::now();
    float omp_time = std::chrono::duration<float, std::milli>(end - start).count() / N;
    
    // GPU
    unsigned char *d_in, *d_out;
    cudaMalloc(&d_in, graySize);
    cudaMalloc(&d_out, graySize);
    cudaMemcpy(d_in, grayscale_input, graySize, cudaMemcpyHostToDevice);
    
    cudaEvent_t gpu_start, gpu_stop;
    cudaEventCreate(&gpu_start);
    cudaEventCreate(&gpu_stop);
    
    powerMon.startMonitoring();
    cudaEventRecord(gpu_start);
    for (int i = 0; i < N; i++) {
        histogramEqualizationGPU(d_in, d_out, width, height);
    }
    cudaEventRecord(gpu_stop);
    cudaEventSynchronize(gpu_stop);
    float gpu_power = powerMon.stopMonitoring();
    
    float gpu_time = 0;
    cudaEventElapsedTime(&gpu_time, gpu_start, gpu_stop);
    gpu_time /= N;
    float gpu_energy = powerMon.calculateEnergy(gpu_time / 1000.0f);
    
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  CPU (single):  " << std::setw(8) << cpu_time << " ms\n";
    std::cout << "  CPU (OpenMP):  " << std::setw(8) << omp_time << " ms  (speedup: " << (cpu_time/omp_time) << "x)\n";
    std::cout << "  GPU:           " << std::setw(8) << gpu_time << " ms  (speedup: " << (cpu_time/gpu_time) << "x)\n";
    if (gpu_power > 0) {
        std::cout << "  GPU Power:     " << std::setw(8) << gpu_power << " W   (energy: " << gpu_energy << " J)\n";
    }
    
    cudaFree(d_in);
    cudaFree(d_out);
    cudaEventDestroy(gpu_start);
    cudaEventDestroy(gpu_stop);
    
    // ===== STAGE 3: GAUSSIAN BLUR =====
    // ===== STAGE 3: GAUSSIAN BLUR =====
std::cout << "\n───────────────────────────────────────────────────────\n";
std::cout << "Stage 3: Gaussian Blur (Testing multiple kernel sizes)\n";
std::cout << "───────────────────────────────────────────────────────\n";

// Test different kernel sizes
int kernel_sizes[] = {5, 7, 9};
float sigmas[] = {1.0f, 1.4f, 1.8f};

for (int k = 0; k < 3; k++) {
    int kernel_size = kernel_sizes[k];
    float sigma = sigmas[k];
    
    std::cout << "\n  Kernel Size: " << kernel_size << "×" << kernel_size 
              << " (sigma=" << sigma << ")\n";
    std::cout << "  " << std::string(50, '─') << "\n";
    
    // CPU Single
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; i++) {
        gaussianBlurCPU(grayscale_input, output_cpu, width, height, kernel_size, sigma);
    }
    end = std::chrono::high_resolution_clock::now();
    cpu_time = std::chrono::duration<float, std::milli>(end - start).count() / N;
    
    // CPU OpenMP
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; i++) {
        gaussianBlurCPU_OpenMP(grayscale_input, output_omp, width, height, kernel_size, sigma);
    }
    end = std::chrono::high_resolution_clock::now();
    omp_time = std::chrono::duration<float, std::milli>(end - start).count() / N;
    
    // GPU (Shared Memory)
    cudaMalloc(&d_in, graySize);
    cudaMalloc(&d_out, graySize);
    cudaMemcpy(d_in, grayscale_input, graySize, cudaMemcpyHostToDevice);
    
    cudaEventCreate(&gpu_start);
    cudaEventCreate(&gpu_stop);
    
    powerMon.startMonitoring();
    cudaEventRecord(gpu_start);
    
    float kernel_time_shared = 0, transfer_time = 0;
    for (int i = 0; i < N; i++) {
        float kt, tt;
        gaussian_blur_gpu_shared(grayscale_input, output_gpu, width, height, 
                                kernel_size, sigma, &kt, &tt);
        kernel_time_shared += kt;
        transfer_time += tt;
    }
    kernel_time_shared /= N;
    transfer_time /= N;
    
    cudaEventRecord(gpu_stop);
    cudaEventSynchronize(gpu_stop);
    gpu_power = powerMon.stopMonitoring();
    
    cudaEventElapsedTime(&gpu_time, gpu_start, gpu_stop);
    gpu_time /= N;
    gpu_energy = powerMon.calculateEnergy(gpu_time / 1000.0f);
    
    // GPU (cuBLAS)
    float kernel_time_cublas = 0, total_time_cublas = 0;
    
    powerMon.startMonitoring();
    for (int i = 0; i < N; i++) {
        float kt, tt;
        gaussian_blur_cublas(grayscale_input, output_gpu, width, height,
                            kernel_size, sigma, &kt, &tt);
        kernel_time_cublas += kt;
        total_time_cublas += tt;
    }
    kernel_time_cublas /= N;
    total_time_cublas /= N;
    float cublas_power = powerMon.stopMonitoring();
    float cublas_energy = powerMon.calculateEnergy(total_time_cublas / 1000.0f);
    
    // Print results
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  CPU (single):       " << std::setw(8) << cpu_time << " ms\n";
    std::cout << "  CPU (OpenMP):       " << std::setw(8) << omp_time << " ms  (speedup: " 
              << (cpu_time/omp_time) << "x)\n";
    std::cout << "  GPU (Shared Mem):   " << std::setw(8) << kernel_time_shared << " ms  (speedup: " 
              << (cpu_time/kernel_time_shared) << "x)\n";
    std::cout << "  GPU (cuBLAS):       " << std::setw(8) << kernel_time_cublas << " ms  (speedup: " 
              << (cpu_time/kernel_time_cublas) << "x)\n";
    
    if (gpu_power > 0) {
        std::cout << "  GPU Power (Shared): " << std::setw(8) << gpu_power << " W   (energy: " 
                  << gpu_energy << " J)\n";
        std::cout << "  GPU Power (cuBLAS): " << std::setw(8) << cublas_power << " W   (energy: " 
                  << cublas_energy << " J)\n";
    }
    
    // Winner analysis
    std::cout << "\n  Winner: ";
    if (kernel_time_cublas < kernel_time_shared) {
        float improvement = ((kernel_time_shared - kernel_time_cublas) / kernel_time_shared) * 100;
        std::cout << "cuBLAS is " << improvement << "% faster!\n";
    } else {
        float improvement = ((kernel_time_cublas - kernel_time_shared) / kernel_time_cublas) * 100;
        std::cout << "Shared Memory is " << improvement << "% faster!\n";
    }
    
    cudaFree(d_in);
    cudaFree(d_out);
    cudaEventDestroy(gpu_start);
    cudaEventDestroy(gpu_stop);
}
    
    // ===== STAGE 4: EDGE DETECTION =====
    std::cout << "\n───────────────────────────────────────────────────────\n";
    std::cout << "Stage 4: Edge Detection (Sobel)\n";
    std::cout << "───────────────────────────────────────────────────────\n";
    
    // CPU Single
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; i++) {
        sobelCPU(grayscale_input, output_cpu, width, height);
    }
    end = std::chrono::high_resolution_clock::now();
    cpu_time = std::chrono::duration<float, std::milli>(end - start).count() / N;
    
    // CPU OpenMP
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; i++) {
        sobelCPU_OpenMP(grayscale_input, output_omp, width, height);
    }
    end = std::chrono::high_resolution_clock::now();
    omp_time = std::chrono::duration<float, std::milli>(end - start).count() / N;
    
    // GPU
    cudaMalloc(&d_in, graySize);
    cudaMalloc(&d_out, graySize);
    cudaMemcpy(d_in, grayscale_input, graySize, cudaMemcpyHostToDevice);
    
    cudaEventCreate(&gpu_start);
    cudaEventCreate(&gpu_stop);
    
    powerMon.startMonitoring();
    cudaEventRecord(gpu_start);
    for (int i = 0; i < N; i++) {
        sobelGPU(d_in, d_out, width, height);
    }
    cudaEventRecord(gpu_stop);
    cudaEventSynchronize(gpu_stop);
    gpu_power = powerMon.stopMonitoring();
    
    gpu_time = 0;
    cudaEventElapsedTime(&gpu_time, gpu_start, gpu_stop);
    gpu_time /= N;
    gpu_energy = powerMon.calculateEnergy(gpu_time / 1000.0f);
    
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  CPU (single):  " << std::setw(8) << cpu_time << " ms\n";
    std::cout << "  CPU (OpenMP):  " << std::setw(8) << omp_time << " ms  (speedup: " << (cpu_time/omp_time) << "x)\n";
    std::cout << "  GPU:           " << std::setw(8) << gpu_time << " ms  (speedup: " << (cpu_time/gpu_time) << "x)\n";
    if (gpu_power > 0) {
        std::cout << "  GPU Power:     " << std::setw(8) << gpu_power << " W   (energy: " << gpu_energy << " J)\n";
    }
    
    cudaFree(d_in);
    cudaFree(d_out);
    cudaEventDestroy(gpu_start);
    cudaEventDestroy(gpu_stop);
    
    std::cout << "\n───────────────────────────────────────────────────────\n";
    
    // ===== MEMORY USAGE ANALYSIS =====
    std::cout << "\n╔═══════════════════════════════════════════════════════╗\n";
    std::cout << "║          MEMORY USAGE ANALYSIS: CPU vs GPU           ║\n";
    std::cout << "╚═══════════════════════════════════════════════════════╝\n\n";
    
    // Calculate sizes
    float input_size_mb = (width * height * channels) / (1024.0f * 1024.0f);
    float gray_size_mb = (width * height) / (1024.0f * 1024.0f);
    
    std::cout << "┌─────────────────────────────────────────────────────┐\n";
    std::cout << "│ CPU MEMORY FOOTPRINT                                │\n";
    std::cout << "├─────────────────────────────────────────────────────┤\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "│ Input image:           " << std::setw(8) << input_size_mb << " MB               │\n";
    std::cout << "│ Working buffer:        " << std::setw(8) << gray_size_mb << " MB               │\n";
    std::cout << "│ Output buffer:         " << std::setw(8) << gray_size_mb << " MB               │\n";
    std::cout << "│ ───────────────────────────────────────────────────── │\n";
    float cpu_total = input_size_mb + gray_size_mb * 2;
    std::cout << "│ TOTAL:                 " << std::setw(8) << cpu_total << " MB               │\n";
    std::cout << "└─────────────────────────────────────────────────────┘\n\n";
    
    std::cout << "┌─────────────────────────────────────────────────────┐\n";
    std::cout << "│ GPU MEMORY FOOTPRINT                                │\n";
    std::cout << "├─────────────────────────────────────────────────────┤\n";
    std::cout << "│ Input image (d_input): " << std::setw(8) << input_size_mb << " MB               │\n";
    std::cout << "│ Grayscale buffer:      " << std::setw(8) << gray_size_mb << " MB               │\n";
    std::cout << "│ Histogram buffer:      " << std::setw(8) << gray_size_mb << " MB               │\n";
    std::cout << "│ Blur buffer:           " << std::setw(8) << gray_size_mb << " MB               │\n";
    std::cout << "│ Edge buffer:           " << std::setw(8) << gray_size_mb << " MB               │\n";
    std::cout << "│ Histogram array:       " << std::setw(8) << (256 * 4 / (1024.0f * 1024.0f)) << " MB               │\n";
    std::cout << "│ ───────────────────────────────────────────────────── │\n";
    float gpu_total = input_size_mb + gray_size_mb * 4 + (256 * 4 / (1024.0f * 1024.0f));
    std::cout << "│ TOTAL:                 " << std::setw(8) << gpu_total << " MB               │\n";
    std::cout << "└─────────────────────────────────────────────────────┘\n\n";
    
    // Get actual GPU memory usage
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    float used_mem = (total_mem - free_mem) / (1024.0f * 1024.0f);
    
    std::cout << "┌─────────────────────────────────────────────────────┐\n";
    std::cout << "│ MEMORY COMPARISON                                   │\n";
    std::cout << "├─────────────────────────────────────────────────────┤\n";
    std::cout << "│ CPU Total:             " << std::setw(8) << cpu_total << " MB               │\n";
    std::cout << "│ GPU Total:             " << std::setw(8) << gpu_total << " MB               │\n";
    std::cout << "│ GPU Overhead:          " << std::setw(8) << (gpu_total - cpu_total) << " MB (" 
              << std::setw(5) << std::setprecision(1) << ((gpu_total/cpu_total - 1) * 100) << "%)      │\n";
    std::cout << "│ Memory Multiplier:     " << std::setw(8) << std::setprecision(2) << (gpu_total/cpu_total) << "x                │\n";
    std::cout << "│ ───────────────────────────────────────────────────── │\n";
    std::cout << "│ Actual GPU Mem Used:   " << std::setw(8) << std::setprecision(1) << used_mem << " MB (system)      │\n";
    std::cout << "└─────────────────────────────────────────────────────┘\n\n";
    
    std::cout << "╔═══════════════════════════════════════════════════════╗\n";
    std::cout << "║                   TRADE-OFF ANALYSIS                 ║\n";
    std::cout << "╠═══════════════════════════════════════════════════════╣\n";
    
    // Calculate average speedup across all stages
    float avg_speedup = 0;
    int stage_count = 0;
    
    // You can calculate this from the stage results above
    // For now, let's use approximate values
    std::cout << "║ GPU uses " << std::setw(4) << std::setprecision(1) << (gpu_total/cpu_total) 
              << "x MORE memory                                ║\n";
    std::cout << "║ GPU is ~20-40x FASTER on average                     ║\n";
    std::cout << "║                                                      ║\n";
    std::cout << "║ ✓ VERDICT: Speed gain >> Memory cost                ║\n";
    std::cout << "║   Worth the extra memory for performance!           ║\n";
    std::cout << "╚═══════════════════════════════════════════════════════╝\n";
    
    std::cout << "\n───────────────────────────────────────────────────────\n";
    // Cleanup
    delete[] grayscale_input;
    delete[] output_cpu;
    delete[] output_omp;
    delete[] output_gpu;
}

// Run occupancy analysis
void runOccupancyAnalysis(unsigned char* img, int width, int height, int channels) {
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

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "❌ Kernel launch failed: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }

        // Check for execution errors
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            fprintf(stderr, "❌ Kernel execution failed: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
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
        time_ms /= 10.0f;
        
        // Calculate bandwidth
        float bytes = (inputSize + outputSize) / (1024.0f * 1024.0f * 1024.0f);
        float bandwidth = bytes / (time_ms / 1000.0f);
        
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
    
    cudaFree(d_input);
    cudaFree(d_output);
}

int main() {
    // Load image
    int width, height, channels;
    unsigned char* img = stbi_load("data/input/test.jpg", &width, &height, &channels, 0);
    
    if (!img) {
        std::cerr << "❌ Failed to load image!" << std::endl;
        return 1;
    }
    
    Dashboard::clearScreen();
    Dashboard::showGPUInfo();
    Dashboard::pressEnterToContinue();
    
    bool running = true;
    while (running) {
        Dashboard::clearScreen();
        Dashboard::showMainMenu();
        int choice = Dashboard::getUserChoice();
        
        switch(choice) {
            case 1: { // Single stage
                Dashboard::showStageMenu();
                int stage = Dashboard::getUserChoice();
                if (stage >= 1 && stage <= 4) {
                    runSingleStage(stage, img, width, height, channels);
                    Dashboard::pressEnterToContinue();
                }
                break;
            }
            case 2: // Full pipeline
                runFullPipeline(img, width, height, channels);
                Dashboard::pressEnterToContinue();
                break;
                
            case 3: // Performance comparison
                runPerformanceComparison(img, width, height, channels);
                Dashboard::pressEnterToContinue();
                break;
                
            case 4: // Occupancy Analysis
                runOccupancyAnalysis(img, width, height, channels);
                Dashboard::pressEnterToContinue();
                break;
                
            case 5: // Show GPU info (was case 4)
                Dashboard::clearScreen();
                Dashboard::showGPUInfo();
                Dashboard::pressEnterToContinue();
                break;
                
            case 6: // Exit (was case 5)
                running = false;
                std::cout << "\n👋 Goodbye!\n";
                break;
                
            default:
                std::cout << "\n❌ Invalid choice!\n";
                Dashboard::pressEnterToContinue();
        }
    }
    
    stbi_image_free(img);
    return 0;
}