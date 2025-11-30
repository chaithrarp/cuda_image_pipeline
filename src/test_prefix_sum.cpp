#include <iostream>
#include <chrono>
#include <cstring>
#include "../include/cpu_baselines.h"

void printArray(const int* arr, int size, const char* name) {
    std::cout << name << ": [";
    int display = (size > 20) ? 20 : size;
    for (int i = 0; i < display; i++) {
        std::cout << arr[i];
        if (i < display - 1) std::cout << ", ";
    }
    if (size > 20) std::cout << ", ... (" << size << " total)";
    std::cout << "]\n";
}

bool verifyPrefixSum(const int* input, const int* output, int size, bool exclusive) {
    for (int i = 0; i < size; i++) {
        int expected = 0;
        if (exclusive) {
            for (int j = 0; j < i; j++) {
                expected += input[j];
            }
        } else {
            for (int j = 0; j <= i; j++) {
                expected += input[j];
            }
        }
        
        if (output[i] != expected) {
            std::cout << "✗ Mismatch at index " << i 
                      << ": expected " << expected 
                      << ", got " << output[i] << "\n";
            return false;
        }
    }
    return true;
}

int main() {
    std::cout << "━━━━━━━━━━━━━━━ PREFIX SUM TEST ━━━━━━━━━━━━━━━\n\n";
    
    // Test 1: Small array (manual verification)
    std::cout << "TEST 1: Small Array (10 elements)\n";
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
    
    int small_size = 10;
    int small_input[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    int small_output_inc[10];
    int small_output_exc[10];
    
    prefixSumCPU(small_input, small_output_inc, small_size, false);
    prefixSumCPU(small_input, small_output_exc, small_size, true);
    
    printArray(small_input, small_size, "Input      ");
    printArray(small_output_inc, small_size, "Inclusive  ");
    printArray(small_output_exc, small_size, "Exclusive  ");
    
    std::cout << "\nExpected Inclusive: [1, 3, 6, 10, 15, 21, 28, 36, 45, 55]\n";
    std::cout << "Expected Exclusive: [0, 1, 3, 6, 10, 15, 21, 28, 36, 45]\n\n";
    
    // Test 2: Histogram-sized array (256 bins)
    std::cout << "TEST 2: Histogram Size (256 bins)\n";
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
    
    const int hist_size = 256;
    int histogram[hist_size];
    
    // Simulate a histogram (random-ish values)
    for (int i = 0; i < hist_size; i++) {
        histogram[i] = (i * 17 + 42) % 50;  // 0-49 range
    }
    
    int cdf_cpu[hist_size];
    int cdf_openmp[hist_size];
    
    // CPU Single-Thread
    auto start = std::chrono::high_resolution_clock::now();
    prefixSumCPU(histogram, cdf_cpu, hist_size, false);
    auto end = std::chrono::high_resolution_clock::now();
    double time_cpu = std::chrono::duration<double, std::milli>(end - start).count();
    
    // CPU OpenMP
    start = std::chrono::high_resolution_clock::now();
    prefixSumOpenMP(histogram, cdf_openmp, hist_size, false);
    end = std::chrono::high_resolution_clock::now();
    double time_openmp = std::chrono::duration<double, std::milli>(end - start).count();
    
    std::cout << "[CPU Single-Thread] Prefix sum time: " << time_cpu << " ms\n";
    std::cout << "[CPU OpenMP] Prefix sum time: " << time_openmp << " ms\n\n";
    
    // Verify correctness
    bool cpu_correct = verifyPrefixSum(histogram, cdf_cpu, hist_size, false);
    bool openmp_correct = verifyPrefixSum(histogram, cdf_openmp, hist_size, false);
    
    std::cout << "CPU Correctness: " << (cpu_correct ? "✓ PASS" : "✗ FAIL") << "\n";
    std::cout << "OpenMP Correctness: " << (openmp_correct ? "✓ PASS" : "✗ FAIL") << "\n\n";
    
    // Compare results
    bool match = true;
    for (int i = 0; i < hist_size; i++) {
        if (cdf_cpu[i] != cdf_openmp[i]) {
            match = false;
            break;
        }
    }
    std::cout << "CPU vs OpenMP: " << (match ? "✓ Results Match" : "✗ Results Differ") << "\n\n";
    
    // Show first/last few values
    std::cout << "Sample CDF values:\n";
    printf("  Index   Histogram   CDF\n");
    printf("  ─────   ─────────   ─────\n");
    for (int i = 0; i < 5; i++) {
        printf("  %3d     %5d       %5d\n", i, histogram[i], cdf_cpu[i]);
    }
    printf("  ...     ...         ...\n");
    for (int i = hist_size - 5; i < hist_size; i++) {
        printf("  %3d     %5d       %5d\n", i, histogram[i], cdf_cpu[i]);
    }
    
    // Test 3: Large array (performance test)
    std::cout << "\n\nTEST 3: Large Array (1M elements)\n";
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
    
    const int large_size = 1000000;
    int* large_input = new int[large_size];
    int* large_output_cpu = new int[large_size];
    int* large_output_openmp = new int[large_size];
    
    for (int i = 0; i < large_size; i++) {
        large_input[i] = 1;  // All ones -> output should be [1,2,3,4,...]
    }
    
    // CPU
    start = std::chrono::high_resolution_clock::now();
    prefixSumCPU(large_input, large_output_cpu, large_size, false);
    end = std::chrono::high_resolution_clock::now();
    time_cpu = std::chrono::duration<double, std::milli>(end - start).count();
    
    // OpenMP
    start = std::chrono::high_resolution_clock::now();
    prefixSumOpenMP(large_input, large_output_openmp, large_size, false);
    end = std::chrono::high_resolution_clock::now();
    time_openmp = std::chrono::duration<double, std::milli>(end - start).count();
    
    std::cout << "[CPU Single-Thread] 1M elements: " << time_cpu << " ms\n";
    std::cout << "[CPU OpenMP] 1M elements: " << time_openmp << " ms\n";
    std::cout << "Speedup: " << (time_cpu / time_openmp) << "x\n\n";
    
    // Quick verification (check last element)
    bool large_correct = (large_output_cpu[large_size - 1] == large_size &&
                         large_output_openmp[large_size - 1] == large_size);
    std::cout << "Correctness check: " << (large_correct ? "✓ PASS" : "✗ FAIL") << "\n";
    std::cout << "  Last element: " << large_output_cpu[large_size - 1] 
              << " (expected: " << large_size << ")\n";
    
    delete[] large_input;
    delete[] large_output_cpu;
    delete[] large_output_openmp;
    
    std::cout << "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
    std::cout << "Step 9 Complete! Ready for GPU implementation.\n";
    std::cout << "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n";
    
    return 0;
}