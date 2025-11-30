#include <iostream>
#include <chrono>
#include <vector>
#include <numeric>
#include <cmath>

#include "stb_image.h"
#include "stb_image_write.h"
#include "cpu_baselines.h"

using namespace std;
using namespace chrono;

pair<float, float> calculateStats(const vector<float>& times) {
    float mean = accumulate(times.begin(), times.end(), 0.0f) / times.size();
    float variance = 0.0f;
    for (float t : times) {
        variance += (t - mean) * (t - mean);
    }
    float stddev = sqrt(variance / times.size());
    return {mean, stddev};
}

int main() {
    cout << "\n=== Histogram Equalization CPU Test ===\n\n";
    
    // Load grayscale image (use output from previous step)
    int width, height, channels;
    unsigned char* img = stbi_load("data/output/grayscale_cpu.jpg", &width, &height, &channels, 1);
    
    if (!img) {
        cerr << "Error: Could not load grayscale image!\n";
        cerr << "Make sure you ran the grayscale test first.\n";
        return 1;
    }
    
    cout << "Image loaded: " << width << "x" << height << "\n";
    cout << "Total pixels: " << width * height << "\n";
    
    // Print original histogram
    printHistogram(img, width, height, "BEFORE: Original Histogram");
    
    // Allocate output buffers
    size_t size = width * height;
    unsigned char* output_single = new unsigned char[size];
    unsigned char* output_openmp = new unsigned char[size];
    
    // ===== Single-threaded test =====
    vector<float> single_times;
    cout << "\nRunning single-threaded (5 iterations)...\n";
    
    for (int i = 0; i < 5; i++) {
        auto start = high_resolution_clock::now();
        histogramEqualizationCPU(img, output_single, width, height);
        auto end = high_resolution_clock::now();
        
        float time_ms = duration<float, milli>(end - start).count();
        single_times.push_back(time_ms);
        cout << "  Run " << (i+1) << ": " << time_ms << " ms\n";
    }
    
    auto [single_mean, single_std] = calculateStats(single_times);
    
    // ===== OpenMP test =====
    vector<float> openmp_times;
    cout << "\nRunning OpenMP multi-threaded (5 iterations)...\n";
    
    for (int i = 0; i < 5; i++) {
        auto start = high_resolution_clock::now();
        histogramEqualizationOpenMP(img, output_openmp, width, height);
        auto end = high_resolution_clock::now();
        
        float time_ms = duration<float, milli>(end - start).count();
        openmp_times.push_back(time_ms);
        cout << "  Run " << (i+1) << ": " << time_ms << " ms\n";
    }
    
    auto [openmp_mean, openmp_std] = calculateStats(openmp_times);
    
    // Print equalized histogram
    printHistogram(output_single, width, height, "AFTER: Equalized Histogram");
    
    // Print summary
    cout << "\n┌─────────────────────────────────────────────┐\n";
    cout << "│       HISTOGRAM EQUALIZATION RESULTS        │\n";
    cout << "├─────────────────────────────────────────────┤\n";
    printf("│ Single-thread:   %6.2f ± %.2f ms          │\n", single_mean, single_std);
    printf("│ OpenMP:          %6.2f ± %.2f ms          │\n", openmp_mean, openmp_std);
    printf("│ ─────────────────────────────────────────── │\n");
    printf("│ Speedup:         %.2fx                     │\n", single_mean / openmp_mean);
    cout << "└─────────────────────────────────────────────┘\n\n";
    
    // Save outputs
    stbi_write_jpg("data/output/histogram_eq_cpu.jpg", width, height, 1, output_single, 95);
    stbi_write_jpg("data/output/histogram_eq_openmp.jpg", width, height, 1, output_openmp, 95);
    
    cout << "✓ Outputs saved:\n";
    cout << "  - data/output/histogram_eq_cpu.jpg\n";
    cout << "  - data/output/histogram_eq_openmp.jpg\n\n";
    
    // Cleanup
    delete[] output_single;
    delete[] output_openmp;
    stbi_image_free(img);
    
    cout << "Step 7 complete! ✓\n\n";
    
    return 0;
}