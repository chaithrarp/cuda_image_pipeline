#include <stdio.h>
#include <cuda_runtime.h>

// Simple kernel that runs on GPU
__global__ void helloCUDA() {
    printf("Hello from GPU thread %d!\n", threadIdx.x);
}

int main() {
    // Print CUDA device info
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    
    printf("=== CUDA Device Info ===\n");
    printf("Found %d CUDA device(s)\n\n", deviceCount);
    
    if (deviceCount > 0) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        
        printf("Device 0: %s\n", prop.name);
        printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
        printf("  Total Global Memory: %.2f GB\n", prop.totalGlobalMem / 1e9);
        printf("  Max Threads per Block: %d\n", prop.maxThreadsPerBlock);
        printf("  Multiprocessors: %d\n", prop.multiProcessorCount);
        printf("\n");
        
        // Launch kernel with 8 threads
        printf("Launching kernel with 8 threads...\n");
        helloCUDA<<<1, 8>>>();
        
        // Wait for GPU to finish
        cudaDeviceSynchronize();
        
        printf("\nCUDA test successful! ✓\n");
    }
    
    return 0;
}