#include <iostream>
#include <chrono>
#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../include/stb_image_write.h"
#include "../include/cpu_baselines.h"

int main() {
    // Load grayscale test image
    int width, height, channels;
    unsigned char* img = stbi_load("data/input/test.jpg", &width, &height, &channels, 1);
    
    if (!img) {
        std::cerr << "Error: Cannot load test.jpg\n";
        return 1;
    }
    
    std::cout << "Image size: " << width << "x" << height << "\n";
    std::cout << "Applying 5x5 Gaussian blur (sigma=1.5)...\n";
    
    // Prepare output
    unsigned char* output = new unsigned char[width * height];
    
    // Time the blur
    auto start = std::chrono::high_resolution_clock::now();
    gaussian_blur_cpu(img, output, width, height, 5, 1.5f);
    auto end = std::chrono::high_resolution_clock::now();
    
    float time_ms = std::chrono::duration<float, std::milli>(end - start).count();
    
    // Save result
    stbi_write_jpg("data/output/blur_cpu.jpg", width, height, 1, output, 95);
    
    std::cout << "\n=== GAUSSIAN BLUR (CPU) ===\n";
    std::cout << "Time: " << time_ms << " ms\n";
    std::cout << "Output saved to data/output/blur_cpu.jpg\n";
    
    stbi_image_free(img);
    delete[] output;
    
    return 0;
}