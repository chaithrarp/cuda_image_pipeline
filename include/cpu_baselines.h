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

#endif