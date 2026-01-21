# Realtime Video Inference Pipeline (C++)

A high-performance, multi-threaded C++17 video inference pipeline designed for real-time perception tasks including object detection and multi-sensor fusion. Built with a modular stage-based architecture using lock-free SPSC queues for low-latency inter-stage communication.

## Performance Benchmark

| Metric | Python | C++ | Speedup |
|--------|--------|-----|---------|
| Total Time (87 frames) | 59,615 ms | 31,749 ms | **1.88x** |
| Average FPS | 1.46 | 2.74 | **1.88x** |
| Avg Time/Frame | 685 ms | 364 ms | **1.88x** |

*Benchmark: MLSF-YOLOv3 with RGB + BEV LiDAR fusion on KITTI dataset (CPU inference)*
!(MLSF Object Detection)[https://github.com/shiv-vignesh/Multi-Sensor-Fusion-ObjectDetection]

## Features

- **Multi-threaded Pipeline**: Each stage runs in a dedicated thread for parallel execution
- **Lock-free Communication**: SPSC (Single-Producer Single-Consumer) queues for zero-contention data passing
- **Multi-modal Support**: RGB images + LiDAR point cloud fusion (BEV maps, depth maps)
- **Configurable**: YAML-based configuration for easy customization
- **Extensible**: Template-based stages support different input/output types
- **PyTorch Integration**: Native libtorch support for model inference

## Architecture

```
┌─────────────┐    ┌──────────────────┐    ┌─────────────┐    ┌──────────────────┐
│ ReaderStage │───>│ PreprocessStage  │───>│ InferStage  │───>│ PostProcessStage │
│  (Thread 1) │    │    (Thread 2)    │    │  (Thread 3) │    │    (Thread 4)    │
└─────────────┘    └──────────────────┘    └─────────────┘    └──────────────────┘
       │                    │                     │                    │
       ▼                    ▼                     ▼                    ▼
 [SPSC Queue]         [SPSC Queue]          [SPSC Queue]         Results
  ImageFrame           ImageTensor           ModelOutput
```

### Design Patterns

| Pattern | Usage |
|---------|-------|
| **Pipeline/Pipes-and-Filters** | Stage-based streaming architecture |
| **Template Method** | Base `Stage` class with virtual lifecycle methods |
| **Producer-Consumer** | SPSC queues between stages |
| **Service Locator** | `RuntimeContext` for shared resources |
| **Factory** | Config-driven stage construction |

## Project Structure

```
realtime-video-inference-cpp/
├── main.cpp                    # Application entry point
├── config/
│   └── config.yaml             # Pipeline configuration
├── pipeline/
│   ├── pipeline.h/.cpp         # Pipeline orchestrator
│   ├── stage.h/.cpp            # Stage base class & implementations
│   └── runtimeContext.h/.cpp   # Queue registry & shared state
├── core/
│   ├── frame/
│   │   └── imageFrame.h        # Data structures (ImageFrame, Tensor, etc.)
│   ├── preprocess/
│   │   └── preprocessor.h/.cpp # Image & LiDAR preprocessing
│   └── postprocess/
│       └── postProcess.h/.cpp  # NMS & bbox decoding
├── dataset/
│   ├── frameSource.h           # Data source interfaces
│   ├── imageSource.cpp         # Image directory reader
│   └── opencvVideoSource.cpp   # Video file reader
├── utils/
│   ├── spscQueue.h             # Lock-free SPSC queue
│   ├── logger.h                # Logging macros
│   └── configLoader.h          # YAML config parser
├── tests/                      # Google Test unit tests
└── third_party/
    └── libtorch/               # PyTorch C++ (v2.9.1)
```

## Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| **libtorch** | 2.9.1 | Tensor operations, model inference |
| **OpenCV** | 4.x | Image/video I/O, preprocessing |
| **yaml-cpp** | 0.7.0 | Configuration parsing |
| **Google Test** | 1.14.0 | Unit testing |
| **CMake** | 3.16+ | Build system |

## Building

### Prerequisites

```bash
# macOS
brew install opencv cmake

# Ubuntu
sudo apt-get install libopencv-dev cmake
```

### Download libtorch

Download the appropriate libtorch version for your platform from [PyTorch](https://pytorch.org/get-started/locally/) and extract to `third_party/libtorch/`.

For macOS ARM64:
```bash
cd third_party
curl -LO https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.9.1.zip
unzip libtorch-macos-arm64-2.9.1.zip
```

**macOS Gatekeeper Fix:**
```bash
sudo xattr -r -d com.apple.quarantine third_party/libtorch
```

### Build

```bash
mkdir build && cd build
cmake ..
cmake --build .
```

### Run Tests

```bash
cd build
ctest --output-on-failure
```

## Configuration

Edit `config/config.yaml` to customize the pipeline:

```yaml
pipeline:
  name: "perception-pipeline"
  log_level: "debug"

queues:
  reader_output:
    capacity: 32
  preprocess_output:
    capacity: 16
  inference_output:
    capacity: 16

stages:
  reader:
    enabled: true
    source_type: "multimodal"  # video, images, multimodal
    source_path: "/path/to/images"
    lidar_source_path: "/path/to/lidar"
    output_queue: "reader_output"
    frame_rate_limit: 30.0

  preprocess:
    enabled: true
    type: "multiModalPreprocessor"
    target_width: 608
    target_height: 608
    lidar_map_type: "bev_map"  # bev_map, depth_map

  inference:
    enabled: true
    model:
      path: "/path/to/model.pt"
      precision: "fp16"
      batch_size: 1

  postprocess:
    enabled: true
    num_classes: 3
    confidence_threshold: 0.15
    nms_threshold: 0.45
    strides:
      scale_0: 32
      scale_1: 16
      scale_2: 8
    anchors:
      scale_0: [[89, 149], [94, 639], [94, 429]]
      scale_1: [[44, 70], [49, 438], [51, 294]]
      scale_2: [[12, 47], [20, 110], [30, 195]]
```

## Usage

```bash
./build/perception
```

The pipeline will:
1. Load configuration from `config/config.yaml`
2. Build queues and stages based on config
3. Start all stage threads
4. Process frames until source is exhausted
5. Output benchmark results

### Example Output

```
========== C++ PIPELINE BENCHMARK ==========
Total frames processed: 87
Total detections: 31
Total time: 31749 ms
Average FPS: 2.74
Avg time per frame: 364 ms
=============================================
```

## Supported Input Sources

| Source Type | Description | Config Value |
|-------------|-------------|--------------|
| **Images** | Directory of PNG/JPG files | `images` |
| **Video** | Video file (MP4, AVI, etc.) | `video` |
| **MultiModal** | KITTI-format RGB + LiDAR | `multimodal` |

## Supported Models

Currently supports **MLSF-YOLOv3** (Multi-Level Sensor Fusion) with:
- RGB image backbone
- LiDAR BEV (Bird's Eye View) map backbone
- Attention-based adaptive fusion

Export your PyTorch model to TorchScript:
```python
traced = torch.jit.trace(model, (example_image, example_lidar))
traced.save("model.pt")
```

## Logging

Log levels are controlled at compile time via `LOG_LEVEL`:

```cpp
LOG_ERROR("Critical error: " << message);
LOG_WARN("Warning: " << message);
LOG_INFO("Info: " << message);
LOG_DEBUG("Debug: " << message);
```

Set in CMake:
```cmake
set(LOG_LEVEL "3" CACHE STRING "Log level: 0=ERROR, 1=WARN, 2=INFO, 3=DEBUG")
```

```

  ---
Pipeline Architecture Design

Overview

┌─────────────────────────────────────────────────────────────────────┐
│                          RuntimeContext                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐ │
│  │  Config  │  │  Queues  │  │ Metrics  │  │   Stage Registry     │ │
│  └──────────┘  └──────────┘  └──────────┘  └──────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────────┐
│                           Scheduler                                  │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  Thread Pool / Per-Stage Threads                            │    │
│  │  start() / stop() / join()                                  │    │
│  └─────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
│
┌─────────────────────────┼─────────────────────────┐
▼                         ▼                         ▼
┌─────────────┐  SPSCQueue  ┌─────────────┐  SPSCQueue  ┌─────────────┐
│ ReaderStage │────────────▶│PreprocessStage│───────────▶│ InferStage  │
└─────────────┘  ImageFrame └─────────────┘ ImageTensor └─────────────┘

  ---


Pipeline
├─ builds stages
├─ builds queues
├─ builds RuntimeContext
└─ hands everything to Scheduler


- Stage abstraction
- RuntimeContext with queues
- Scheduler executing stages in threads
- Pipeline orchestrating everything

Stage represents a logical transformation in the pipeline. Three example stages: ReaderStage, PreprocessStage, InferStage

Stage::process() 
    pop input
    compute
    push output


Scheduler
└─ repeatedly calls Stage::process()
├─ uses RuntimeContext
└─ moves data through queues
