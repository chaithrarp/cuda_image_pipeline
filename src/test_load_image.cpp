#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"

#include <iostream>

int main() {
    std::cout << "=== Image Load Test ===" << std::endl;
    
    int width, height, channels;
    
    // Try to load the image
    unsigned char* img = stbi_load("data/input/test.jpg", &width, &height, &channels, 0);
    
    if (!img) {
        std::cerr << "Failed to load image. Trying .png..." << std::endl;
        img = stbi_load("data/input/test.png", &width, &height, &channels, 0);
    }
    
    if (img) {
        std::cout << "✓ Image loaded successfully!" << std::endl;
        std::cout << "  Dimensions: " << width << " x " << height << std::endl;
        std::cout << "  Channels: " << channels << " (";
        if (channels == 1) std::cout << "Grayscale";
        else if (channels == 3) std::cout << "RGB";
        else if (channels == 4) std::cout << "RGBA";
        std::cout << ")" << std::endl;
        std::cout << "  Total pixels: " << (width * height) << std::endl;
        std::cout << "  Memory size: " << (width * height * channels / 1024.0) << " KB" << std::endl;
        
        stbi_image_free(img);
        std::cout << "\nStep 3 complete! ✓" << std::endl;
    } else {
        std::cerr << "✗ Failed to load image. Check the file path!" << std::endl;
        return 1;
    }
    
    return 0;
}