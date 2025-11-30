#ifndef OCCUPANCY_H
#define OCCUPANCY_H

#include <cuda_runtime.h>
#include <iostream>
#include <vector>

struct OccupancyResult {
    dim3 blockSize;
    int occupancy;
    float time_ms;
    float bandwidth_GBps;
};

class OccupancyAnalyzer {
public:
    // Test different block sizes and find optimal
    static std::vector<OccupancyResult> analyzeKernel(
        const char* kernelName,
        void (*testFunc)(dim3, dim3, int, int),
        int width, int height
    );
    
    // Calculate theoretical occupancy
    static int calculateOccupancy(dim3 blockSize, size_t dynamicSharedMem = 0);
    
    // Print results table
    static void printResults(const std::vector<OccupancyResult>& results, const char* kernelName);
    
    // Get device properties
    static void printDeviceInfo();
};

#endif