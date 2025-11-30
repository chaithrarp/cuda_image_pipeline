#include <iostream>
#include <chrono>
#include "cpu_baselines.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

int main() {
    // Load image
    int width, height, channels;
    unsigned char* img = stbi_load("data/input/test.jpg", &width, &height, &channels, 1);
    
    if (!img) {
        std::cerr << "Failed to load image!" << std::endl;
        return 1;
    }
    
    std::cout << "Image loaded: " << width << "×" << height << " (grayscale)\n";
    
    // Allocate output
    unsigned char* output = new unsigned char[width * height];
    
    // Run CPU Sobel
    auto start = std::chrono::high_resolution_clock::now();
    sobelCPU(img, output, width, height);
    auto end = std::chrono::high_resolution_clock::now();
    
    double cpu_time = std::chrono::duration<double, std::milli>(end - start).count();
    
    // Save result
    stbi_write_jpg("data/output/edges_cpu.jpg", width, height, 1, output, 95);
    
    std::cout << "✓ CPU Sobel time: " << cpu_time << " ms\n";
    std::cout << "✓ Output saved: data/output/edges_cpu.jpg\n";
    
    // Cleanup
    stbi_image_free(img);
    delete[] output;
    
    return 0;
}