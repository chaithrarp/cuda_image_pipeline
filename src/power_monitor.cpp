#include "power_monitor.h"
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cstdlib>
#include <thread>
#include <chrono>
#include <atomic>

std::atomic<bool> g_monitoring(false);
std::vector<float> g_power_samples;

PowerMonitor::PowerMonitor() : monitoring(false) {}

float PowerMonitor::getCurrentPower() {
    // Run nvidia-smi to get current power draw
    FILE* pipe = _popen("nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits", "r");
    if (!pipe) {
        return -1.0f;
    }
    
    char buffer[128];
    std::string result = "";
    while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        result += buffer;
    }
    _pclose(pipe);
    
    try {
        return std::stof(result);
    } catch (...) {
        return -1.0f;
    }
}

void PowerMonitor::startMonitoring() {
    monitoring = true;
    power_samples.clear();
    g_monitoring = true;
    g_power_samples.clear();
    
    // Start background thread to sample power
    std::thread([this]() {
        while (g_monitoring) {
            float power = getCurrentPower();
            if (power > 0) {
                g_power_samples.push_back(power);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100)); // Sample every 100ms
        }
    }).detach();
}

float PowerMonitor::stopMonitoring() {
    g_monitoring = false;
    monitoring = false;
    
    // Wait a bit for thread to finish
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    
    power_samples = g_power_samples;
    return getAveragePower();
}

std::vector<float> PowerMonitor::getSamples() const {
    return power_samples;
}

float PowerMonitor::getAveragePower() const {
    if (power_samples.empty()) return 0.0f;
    
    float sum = 0.0f;
    for (float p : power_samples) {
        sum += p;
    }
    return sum / power_samples.size();
}

float PowerMonitor::getMinPower() const {
    if (power_samples.empty()) return 0.0f;
    return *std::min_element(power_samples.begin(), power_samples.end());
}

float PowerMonitor::getMaxPower() const {
    if (power_samples.empty()) return 0.0f;
    return *std::max_element(power_samples.begin(), power_samples.end());
}

float PowerMonitor::calculateEnergy(float time_seconds) const {
    // Energy (Joules) = Power (Watts) × Time (seconds)
    return getAveragePower() * time_seconds;
}