#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../include/stb_image_write.h"

#include <iostream>
#include <string>

// Load image
unsigned char* loadImage(const char* filename, int* width, int* height, int* channels) {
    unsigned char* img = stbi_load(filename, width, height, channels, 0);
    if (!img) {
        std::cerr << "Error: Could not load image " << filename << std::endl;
        return nullptr;
    }
    std::cout << "Loaded image: " << *width << "x" << *height << " with " << *channels << " channels" << std::endl;
    return img;
}

// Save image
bool saveImage(const char* filename, unsigned char* data, int width, int height, int channels) {
    int result = stbi_write_jpg(filename, width, height, channels, data, 95);
    if (result) {
        std::cout << "Saved image: " << filename << std::endl;
        return true;
    }
    std::cerr << "Error: Could not save image " << filename << std::endl;
    return false;
}

// Free image memory
void freeImage(unsigned char* img) {
    stbi_image_free(img);
}