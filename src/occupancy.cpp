#include "occupancy.h"
#include <iomanip>
#include <algorithm>

int OccupancyAnalyzer::calculateOccupancy(dim3 blockSize, size_t dynamicSharedMem) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    int threadsPerBlock = blockSize.x * blockSize.y * blockSize.z;
    // ✅ FIX: Now uses actual GPU property instead of hardcoded 2048
    int maxBlocksPerSM = prop.maxThreadsPerMultiProcessor / threadsPerBlock;
    
    // Limit by registers, shared memory, etc.
    if (maxBlocksPerSM > prop.maxBlocksPerMultiProcessor) {
        maxBlocksPerSM = prop.maxBlocksPerMultiProcessor;
    }
    
    int activeThreads = maxBlocksPerSM * threadsPerBlock;
    int occupancy = (activeThreads * 100) / prop.maxThreadsPerMultiProcessor;
    
    return occupancy;
}

void OccupancyAnalyzer::printDeviceInfo() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    std::cout << "\n╔═══════════════════════════════════════════════════════╗\n";
    std::cout << "║              GPU COMPUTE CAPABILITIES                ║\n";
    std::cout << "╚═══════════════════════════════════════════════════════╝\n";
    std::cout << "  Max Threads per Block:        " << prop.maxThreadsPerBlock << "\n";
    std::cout << "  Max Threads per SM:           " << prop.maxThreadsPerMultiProcessor << "\n";
    std::cout << "  Max Blocks per SM:            " << prop.maxBlocksPerMultiProcessor << "\n";
    std::cout << "  Shared Memory per Block:      " << (prop.sharedMemPerBlock / 1024) << " KB\n";
    std::cout << "  Registers per Block:          " << prop.regsPerBlock << "\n";
    std::cout << "  Warp Size:                    " << prop.warpSize << "\n";
    std::cout << "  Number of SMs:                " << prop.multiProcessorCount << "\n";
    std::cout << "\n";
}

void OccupancyAnalyzer::printResults(const std::vector<OccupancyResult>& results, const char* kernelName) {
    std::cout << "\n╔════════════════════════════════════════════════════════════╗\n";
    std::cout << "║  OCCUPANCY ANALYSIS: " << std::left << std::setw(36) << kernelName << "║\n";
    std::cout << "╠════════════════════════════════════════════════════════════╣\n";
    std::cout << "║ Block Size │ Occupancy │   Time    │  Bandwidth          ║\n";
    std::cout << "╠════════════════════════════════════════════════════════════╣\n";
    
    // Find best time
    float best_time = results[0].time_ms;
    for (const auto& r : results) {
        if (r.time_ms < best_time) best_time = r.time_ms;
    }
    
    for (const auto& r : results) {
        std::cout << "║ " 
                  << std::setw(3) << r.blockSize.x << "×" 
                  << std::setw(3) << std::left << r.blockSize.y << " │ "
                  << std::setw(8) << std::right << r.occupancy << "% │ "
                  << std::setw(7) << std::fixed << std::setprecision(3) << r.time_ms << " ms │ "
                  << std::setw(7) << std::setprecision(2) << r.bandwidth_GBps << " GB/s";
        
        if (r.time_ms == best_time) {
            std::cout << " ★ ║\n";  // Mark best performer
        } else {
            std::cout << "   ║\n";
        }
    }
    
    std::cout << "╚════════════════════════════════════════════════════════════╝\n";
    std::cout << "★ = Best performance\n\n";
}