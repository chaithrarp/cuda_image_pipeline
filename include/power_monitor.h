#ifndef POWER_MONITOR_H
#define POWER_MONITOR_H

#include <vector>
#include <string>

class PowerMonitor {
private:
    std::vector<float> power_samples;
    bool monitoring;
    
public:
    PowerMonitor();
    
    // Start monitoring in background
    void startMonitoring();
    
    // Stop monitoring and return average power
    float stopMonitoring();
    
    // Get current GPU power (single sample)
    static float getCurrentPower();
    
    // Get all samples
    std::vector<float> getSamples() const;
    
    // Calculate statistics
    float getAveragePower() const;
    float getMinPower() const;
    float getMaxPower() const;
    
    // Calculate energy (Joules) given time in seconds
    float calculateEnergy(float time_seconds) const;
};

#endif