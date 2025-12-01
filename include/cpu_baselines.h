#ifndef CPU_BASELINES_H
#define CPU_BASELINES_H

// Grayscale conversions
void grayscaleCPU(const unsigned char* input, unsigned char* output, 
                  int width, int height, int channels);

void grayscaleCPU_OpenMP(const unsigned char* input, unsigned char* output, 
                         int width, int height, int channels);

// Histogram Equalization
void histogramEqualizationCPU(const unsigned char* input, unsigned char* output,
                              int width, int height);

void histogramEqualizationCPU_OpenMP(const unsigned char* input, unsigned char* output,
                                     int width, int height);

// Gaussian Blur

void gaussianBlurCPU(unsigned char* input, unsigned char* output, 
                     int width, int height, int kernel_size = 5, float sigma = 1.0f);

void gaussianBlurCPU_OpenMP(unsigned char* input, unsigned char* output, 
                           int width, int height, int kernel_size = 5, float sigma = 1.0f);

// Sobel Edge Detection
void sobelCPU(unsigned char* input, unsigned char* output, int width, int height);

void sobelCPU_OpenMP(unsigned char* input, unsigned char* output, int width, int height);

// Histogram utility
void printHistogram(const unsigned char* data, int width, int height);

// Alias functions for compatibility
void gaussian_blur_cpu(unsigned char* input, unsigned char* output, 
                       int width, int height, int kernel_size = 5, float sigma = 1.0f);

void histogram_equalization_cpu(const unsigned char* input, unsigned char* output,
                                int width, int height);

void histogramEqualizationOpenMP(const unsigned char* input, unsigned char* output,
                                 int width, int height);

// Prefix Sum
void prefixSumCPU(const int* input, int* output, int size, bool exclusive = false);

void prefixSumOpenMP(const int* input, int* output, int size, bool exclusive = false);

#endif