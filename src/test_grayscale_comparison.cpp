#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../include/stb_image_write.h"
#include "../include/cpu_baselines.h"

#include <iostream>

int main() {
    std::cout << "=== Grayscale CPU Comparison ===" << std::endl;
    
    // Load image
    int width, height, channels;
    unsigned char* input = stbi_load("data/input/test.jpg", &width, &height, &channels, 0);
    if (!input) {
        input = stbi_load("data/input/test.png", &width, &height, &channels, 0);
    }
    
    if (!input) {
        std::cerr << "Failed to load image!" << std::endl;
        return 1;
    }
    
    std::cout << "Image: " << width << "x" << height << ", " << channels << " channels" << std::endl;
    std::cout << "Total pixels: " << (width * height) << std::endl;
    std::cout << "\n--- Running 5 iterations each ---\n" << std::endl;
    
    // Allocate output
    unsigned char* output = new unsigned char[width * height];
    
    // Warm-up
    grayscaleCPU(input, output, width, height, channels);
    grayscaleCPU_OpenMP(input, output, width, height, channels);
    
    std::cout << "\n=== Single-threaded ===" << std::endl;
    for (int i = 0; i < 5; i++) {
        std::cout << "Run " << (i+1) << ": ";
        grayscaleCPU(input, output, width, height, channels);
    }
    
    std::cout << "\n=== Multi-threaded (OpenMP) ===" << std::endl;
    for (int i = 0; i < 5; i++) {
        std::cout << "Run " << (i+1) << ": ";
        grayscaleCPU_OpenMP(input, output, width, height, channels);
    }
    
    // Save result
    stbi_write_jpg("data/output/grayscale_openmp.jpg", width, height, 1, output, 95);
    std::cout << "\nSaved: data/output/grayscale_openmp.jpg" << std::endl;
    
    // Cleanup
    stbi_image_free(input);
    delete[] output;
    
    std::cout << "\nStep 5 complete! ✓" << std::endl;
    return 0;
}