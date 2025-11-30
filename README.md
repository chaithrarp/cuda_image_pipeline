# CUDA Image Pipeline

Small utility project that processes images with CUDA and includes a simple GPU power-monitoring helper (PowerMonitor) that samples GPU power using `nvidia-smi`.

## Contents
- src/ — source files (including power_monitor.cpp)
- CMakeLists.txt — project build configuration (if present)
- README.md — this file

## Features
- Basic CUDA-based image processing pipeline (see src/)
- Power measurement helper that samples GPU power via `nvidia-smi`
- Simple API to start/stop monitoring and to get sample statistics (min/max/avg/energy)

## Prerequisites
- NVIDIA GPU + up-to-date NVIDIA driver
- `nvidia-smi` available on PATH (installed with NVIDIA drivers) for power monitoring
- CUDA Toolkit (matching your GPU/driver)
- CMake (3.15+ recommended)
- A C/C++ compiler (MSVC on Windows, GCC/Clang on Linux)
- Optional: Ninja, Visual Studio, or other build system

## Build (Windows)
Open a developer command prompt appropriate for your toolchain (e.g. "x64 Native Tools Command Prompt for VS 20xx"):

- Using CMake + Visual Studio:
  cmake -S . -B build -G "Visual Studio 17 2022"
  cmake --build build --config Release

- Using CMake + Ninja:
  cmake -S . -B build -G Ninja
  cmake --build build --config Release

## Build (Linux)
Install CUDA, CMake and a compiler, then:
  mkdir -p build && cd build
  cmake ..
  make -j$(nproc)

Adjust generator/configuration as needed for your environment.

## Running
- After building, run the produced executable from the build/bin or build/ directory (name depends on your project CMake setup).
- If your app accepts CLI arguments, refer to the code's main() for details.

Example:
  ./cuda_image_pipeline --input input.jpg --output out.jpg

## Power monitoring notes (PowerMonitor)
- The PowerMonitor implementation uses `nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits` to sample instantaneous GPU power.
- Requirements:
  - `nvidia-smi` must be installed and accessible.
  - On Windows, the example uses `_popen()`; on other platforms you may need to adapt the code to use `popen()` or platform-appropriate process APIs.
- API (conceptual):
  - startMonitoring(): begins sampling (background thread, sample interval ~100 ms)
  - stopMonitoring(): stops sampling and returns average power
  - getSamples(): returns recorded samples
  - getAveragePower(), getMinPower(), getMaxPower(), calculateEnergy(time_seconds)

Energy calculation: Energy (Joules) = Power (Watts) × Time (seconds)

## Example usage (pseudo)
- Start monitor before the workload, stop after:
  PowerMonitor pm;
  pm.startMonitoring();
  runYourCudaWorkload();
  float avg = pm.stopMonitoring();
  auto samples = pm.getSamples();

## Troubleshooting
- If power readings are -1 or zero:
  - Confirm `nvidia-smi` is on PATH and runs manually.
  - Ensure correct permissions and that the GPU driver supports the queried metrics.
- If sampling thread doesn't stop cleanly:
  - Give a short delay after stopMonitoring() to allow the background thread to join/finish sampling or implement proper thread join in code.

## Contributing
- Fork, make changes, and open a pull request.
- Run linters/formatters and include build instructions for any new dependencies.

## License
MIT — see LICENSE file if present. If you don't have a license file, add one or replace this section with your chosen license.

## Contact
For issues, debug logs, or questions, open an issue in the repo or contact the maintainer listed in project metadata.
