#include "dashboard.h"
#include <iostream>
#include <cuda_runtime.h>
#include <cstdlib>

void Dashboard::clearScreen() {
    system("cls");  // Windows
}

void Dashboard::showGPUInfo() {
    std::cout << "\n";
    std::cout << "╔═══════════════════════════════════════════════════════╗\n";
    std::cout << "║          GPU IMAGE PIPELINE - SYSTEM INFO            ║\n";
    std::cout << "╚═══════════════════════════════════════════════════════╝\n\n";
    
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    
    if (deviceCount == 0) {
        std::cout << "❌ No CUDA devices found!\n";
        return;
    }
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    std::cout << "🎮 GPU Name:           " << prop.name << "\n";
    std::cout << "💾 Total Memory:       " << (prop.totalGlobalMem / 1024.0 / 1024.0 / 1024.0) << " GB\n";
    std::cout << "⚡ Compute Capability: " << prop.major << "." << prop.minor << "\n";
    std::cout << "🔢 Multiprocessors:    " << prop.multiProcessorCount << "\n";
    std::cout << "⏱️  Max Threads/Block:  " << prop.maxThreadsPerBlock << "\n";
    
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    std::cout << "📊 Available Memory:   " << (free_mem / 1024.0 / 1024.0) << " MB / " 
              << (total_mem / 1024.0 / 1024.0) << " MB\n";
    
    std::cout << "\n";
}

void Dashboard::showMainMenu() {
    std::cout << "╔═══════════════════════════════════════════════════════╗\n";
    std::cout << "║              MAIN MENU - SELECT ACTION               ║\n";
    std::cout << "╠═══════════════════════════════════════════════════════╣\n";
    std::cout << "║  1. Run Single Stage (Choose specific stage)        ║\n";
    std::cout << "║  2. Run Full Pipeline (All 4 stages chained)        ║\n";
    std::cout << "║  3. Run Performance Comparison (CPU vs GPU)         ║\n";
    std::cout << "║  4. Occupancy Analysis (Optimize block size)        ║\n";
    std::cout << "║  5. View GPU Info Again                             ║\n";
    std::cout << "║  6. Exit                                            ║\n";
    std::cout << "╚═══════════════════════════════════════════════════════╝\n";
    std::cout << "\nEnter choice (1-6): ";
}

void Dashboard::showStageMenu() {
    std::cout << "\n╔═══════════════════════════════════════════════════════╗\n";
    std::cout << "║            SELECT STAGE TO RUN (GPU ONLY)            ║\n";
    std::cout << "╠═══════════════════════════════════════════════════════╣\n";
    std::cout << "║  1. Grayscale Conversion                             ║\n";
    std::cout << "║  2. Histogram Equalization                           ║\n";
    std::cout << "║  3. Gaussian Blur                                    ║\n";
    std::cout << "║  4. Edge Detection (Sobel)                           ║\n";
    std::cout << "║  5. Back to Main Menu                                ║\n";
    std::cout << "╚═══════════════════════════════════════════════════════╝\n";
    std::cout << "\nEnter choice (1-5): ";
}

int Dashboard::getUserChoice() {
    int choice;
    std::cin >> choice;
    return choice;
}

void Dashboard::pressEnterToContinue() {
    std::cout << "\nPress Enter to continue...";
    std::cin.ignore();
    std::cin.get();
}