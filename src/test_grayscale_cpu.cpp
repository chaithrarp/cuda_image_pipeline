#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../include/stb_image_write.h"
#include "../include/cpu_baselines.h"

#include <iostream>

int main() {
    std::cout << "=== Grayscale CPU Test ===" << std::endl;
    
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
    
    // Allocate output
    unsigned char* output = new unsigned char[width * height];
    
    // Run CPU grayscale
    grayscaleCPU(input, output, width, height, channels);
    
    // Save result
    stbi_write_jpg("data/output/grayscale_cpu.jpg", width, height, 1, output, 95);
    std::cout << "Saved: data/output/grayscale_cpu.jpg" << std::endl;
    
    // Cleanup
    stbi_image_free(input);
    delete[] output;
    
    std::cout << "\nStep 4 complete! ✓" << std::endl;
    return 0;
}