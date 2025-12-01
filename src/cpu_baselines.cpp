#include "cpu_baselines.h"
#include "../include/cpu_baselines.h"
#include <chrono>
#include <iostream>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstring>


#ifdef _OPENMP
#include <omp.h>
#endif

// ============= GRAYSCALE =============

void grayscaleCPU(const unsigned char* input, unsigned char* output, 
                  int width, int height, int channels) {
    if (channels == 1) {
        memcpy(output, input, width * height);
        return;
    }
    
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            int idx = (i * width + j) * channels;
            int out_idx = i * width + j;
            
            unsigned char r = input[idx];
            unsigned char g = input[idx + 1];
            unsigned char b = input[idx + 2];
            
            output[out_idx] = static_cast<unsigned char>(0.299f * r + 0.587f * g + 0.114f * b);
        }
    }
}

void grayscaleCPU_OpenMP(const unsigned char* input, unsigned char* output, 
                         int width, int height, int channels) {
    if (channels == 1) {
        memcpy(output, input, width * height);
        return;
    }
    
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            int idx = (i * width + j) * channels;
            int out_idx = i * width + j;
            
            unsigned char r = input[idx];
            unsigned char g = input[idx + 1];
            unsigned char b = input[idx + 2];
            
            output[out_idx] = static_cast<unsigned char>(0.299f * r + 0.587f * g + 0.114f * b);
        }
    }
}

// ============= HISTOGRAM EQUALIZATION =============

void histogramEqualizationCPU(const unsigned char* input, unsigned char* output,
                              int width, int height) {
    int size = width * height;
    
    // Compute histogram
    int hist[256] = {0};
    for (int i = 0; i < size; i++) {
        hist[input[i]]++;
    }
    
    // Compute CDF
    int cdf[256];
    cdf[0] = hist[0];
    for (int i = 1; i < 256; i++) {
        cdf[i] = cdf[i-1] + hist[i];
    }
    
    // Find min CDF
    int cdf_min = cdf[0];
    for (int i = 0; i < 256; i++) {
        if (cdf[i] > 0) {
            cdf_min = cdf[i];
            break;
        }
    }
    
    // Apply equalization
    for (int i = 0; i < size; i++) {
        int val = input[i];
        output[i] = static_cast<unsigned char>(
            ((cdf[val] - cdf_min) * 255.0f) / (size - cdf_min)
        );
    }
}

void histogramEqualizationCPU_OpenMP(const unsigned char* input, unsigned char* output,
                                     int width, int height) {
    int size = width * height;
    
    // Compute histogram (parallel reduction)
    int hist[256] = {0};
    
    #pragma omp parallel
    {
        int local_hist[256] = {0};
        
        #pragma omp for nowait
        for (int i = 0; i < size; i++) {
            local_hist[input[i]]++;
        }
        
        #pragma omp critical
        for (int i = 0; i < 256; i++) {
            hist[i] += local_hist[i];
        }
    }
    
    // Compute CDF (sequential)
    int cdf[256];
    cdf[0] = hist[0];
    for (int i = 1; i < 256; i++) {
        cdf[i] = cdf[i-1] + hist[i];
    }
    
    // Find min CDF
    int cdf_min = cdf[0];
    for (int i = 0; i < 256; i++) {
        if (cdf[i] > 0) {
            cdf_min = cdf[i];
            break;
        }
    }
    
    // Apply equalization (parallel)
    #pragma omp parallel for
    for (int i = 0; i < size; i++) {
        int val = input[i];
        output[i] = static_cast<unsigned char>(
            ((cdf[val] - cdf_min) * 255.0f) / (size - cdf_min)
        );
    }
}

// ============= GAUSSIAN BLUR =============

void gaussianBlurCPU(unsigned char* input, unsigned char* output, 
                     int width, int height, int kernel_size, float sigma) {
    auto start = std::chrono::high_resolution_clock::now();
    
    int half = kernel_size / 2;
    
    // Generate Gaussian kernel
    float* kernel = new float[kernel_size * kernel_size];
    float sum = 0.0f;
    
    for (int y = -half; y <= half; y++) {
        for (int x = -half; x <= half; x++) {
            float exponent = -(x*x + y*y) / (2.0f * sigma * sigma);
            float value = expf(exponent);
            kernel[(y + half) * kernel_size + (x + half)] = value;
            sum += value;
        }
    }
    
    // Normalize
    for (int i = 0; i < kernel_size * kernel_size; i++) {
        kernel[i] /= sum;
    }
    
    // Apply convolution
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            float pixel_sum = 0.0f;
            
            for (int ky = -half; ky <= half; ky++) {
                for (int kx = -half; kx <= half; kx++) {
                    int ix = std::min(std::max(x + kx, 0), width - 1);
                    int iy = std::min(std::max(y + ky, 0), height - 1);
                    
                    unsigned char pixel = input[iy * width + ix];
                    float weight = kernel[(ky + half) * kernel_size + (kx + half)];
                    pixel_sum += pixel * weight;
                }
            }
            
            output[y * width + x] = (unsigned char)(std::min(std::max(pixel_sum, 0.0f), 255.0f));
        }
    }
    
    delete[] kernel;
    
    
}

void gaussianBlurCPU_OpenMP(unsigned char* input, unsigned char* output, 
                           int width, int height, int kernel_size, float sigma) {
    auto start = std::chrono::high_resolution_clock::now();
    
    int half = kernel_size / 2;
    
    // Generate Gaussian kernel
    float* kernel = new float[kernel_size * kernel_size];
    float sum = 0.0f;
    
    for (int y = -half; y <= half; y++) {
        for (int x = -half; x <= half; x++) {
            float exponent = -(x*x + y*y) / (2.0f * sigma * sigma);
            float value = expf(exponent);
            kernel[(y + half) * kernel_size + (x + half)] = value;
            sum += value;
        }
    }
    
    // Normalize
    for (int i = 0; i < kernel_size * kernel_size; i++) {
        kernel[i] /= sum;
    }
    
    // Apply convolution with OpenMP
    #pragma omp parallel for collapse(2)
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            float pixel_sum = 0.0f;
            
            for (int ky = -half; ky <= half; ky++) {
                for (int kx = -half; kx <= half; kx++) {
                    int ix = std::min(std::max(x + kx, 0), width - 1);
                    int iy = std::min(std::max(y + ky, 0), height - 1);
                    
                    unsigned char pixel = input[iy * width + ix];
                    float weight = kernel[(ky + half) * kernel_size + (kx + half)];
                    pixel_sum += pixel * weight;
                }
            }
            
            output[y * width + x] = (unsigned char)(std::min(std::max(pixel_sum, 0.0f), 255.0f));
        }
    }
    
    delete[] kernel;
    
    
}

void sobelCPU(unsigned char* input, unsigned char* output, int width, int height) {
    const int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    const int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int sumX = 0, sumY = 0;
            
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int ny = y + ky;
                    int nx = x + kx;
                    
                    ny = std::max(0, std::min(height - 1, ny));
                    nx = std::max(0, std::min(width - 1, nx));
                    
                    unsigned char pixel = input[ny * width + nx];
                    sumX += pixel * Gx[ky + 1][kx + 1];
                    sumY += pixel * Gy[ky + 1][kx + 1];
                }
            }
            
            int magnitude = static_cast<int>(sqrt(sumX * sumX + sumY * sumY));
            output[y * width + x] = static_cast<unsigned char>(std::min(255, magnitude));
        }
    }
}

void sobelCPU_OpenMP(unsigned char* input, unsigned char* output, int width, int height) {
    const int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    const int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    
    #pragma omp parallel for collapse(2)
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int sumX = 0, sumY = 0;
            
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int ny = y + ky;
                    int nx = x + kx;
                    
                    ny = std::max(0, std::min(height - 1, ny));
                    nx = std::max(0, std::min(width - 1, nx));
                    
                    unsigned char pixel = input[ny * width + nx];
                    sumX += pixel * Gx[ky + 1][kx + 1];
                    sumY += pixel * Gy[ky + 1][kx + 1];
                }
            }
            
            int magnitude = static_cast<int>(sqrt(sumX * sumX + sumY * sumY));
            output[y * width + x] = static_cast<unsigned char>(std::min(255, magnitude));
        }
    }
}

// ============= HISTOGRAM UTILITY =============

void printHistogram(const unsigned char* data, int width, int height) {
    int hist[256] = {0};
    int size = width * height;
    
    // Build histogram
    for (int i = 0; i < size; i++) {
        hist[data[i]]++;
    }
    
    // Print histogram
    for (int i = 0; i < 256; i++) {
        if (hist[i] > 0) {
            std::cout << "Bin " << i << ": " << hist[i] << std::endl;
        }
    }
}

// ============= COMPATIBILITY ALIASES =============

void gaussian_blur_cpu(unsigned char* input, unsigned char* output, 
                       int width, int height, int kernel_size, float sigma) {
    gaussianBlurCPU(input, output, width, height, kernel_size, sigma);
}

void histogram_equalization_cpu(const unsigned char* input, unsigned char* output,
                                int width, int height) {
    histogramEqualizationCPU(input, output, width, height);
}

void histogramEqualizationOpenMP(const unsigned char* input, unsigned char* output,
                                 int width, int height) {
    histogramEqualizationCPU_OpenMP(input, output, width, height);
}

// ============= PREFIX SUM =============

void prefixSumCPU(const int* input, int* output, int size, bool exclusive) {
    if (exclusive) {
        output[0] = 0;
        for (int i = 1; i < size; i++) {
            output[i] = output[i-1] + input[i-1];
        }
    } else {
        output[0] = input[0];
        for (int i = 1; i < size; i++) {
            output[i] = output[i-1] + input[i];
        }
    }
}

void prefixSumOpenMP(const int* input, int* output, int size, bool exclusive) {
    if (exclusive) {
        output[0] = 0;
        #pragma omp parallel for
        for (int i = 1; i < size; i++) {
            output[i] = output[i-1] + input[i-1];
        }
    } else {
        output[0] = input[0];
        #pragma omp parallel for
        for (int i = 1; i < size; i++) {
            output[i] = output[i-1] + input[i];
        }
    }
}