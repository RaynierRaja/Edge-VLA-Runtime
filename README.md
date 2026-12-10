# Edge-VLA-Runtime

![C++20](https://img.shields.io/badge/C%2B%2B-20-blue) ![Apple Metal](https://img.shields.io/badge/GPU-Apple%20Metal-black) ![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-green)

A C++20 and Apple Metal inference runtime with an automated pass/fail qualification bench for running quantized vision-action models on continuous camera streams.

---

## Problem

Running vision-language and vision-action models on live video feeds hits three bottlenecks on edge hardware:
1. **Redundant frame compute:** Consecutive camera frames share 70–90% static background, yet standard encoders reprocess every pixel on every tick.
2. **Latency jitter (`p99` spikes):** Dynamic heap allocations and Python orchestration introduce tail-latency spikes that break fixed-rate control loops.
3. **Silent accuracy regressions:** Aggressive pruning or quantization can degrade predictions or miss sudden scene transitions without an automated gate.

**Edge-VLA-Runtime** pre-allocates frame memory in a static C++20 ring buffer, runs an Apple Metal compute pass (`frame_diff_mask.metal`) to skip unchanged `16x16` patches and reuse cached patch embeddings, and enforces strict `p99` latency, RAM, accuracy, and uncertainty thresholds via `--qualify`.

---

## Architecture

```mermaid
flowchart LR
    A["Camera Stream (224x224 PPM/RGB)"] --> B["StaticFrameRingBuffer (Zero Heap Allocs)"]
    B --> C["Metal / CPU Patch-Diff (16x16 L1)"]
    C -->|Static tiles| D["Cached Patch Embeddings (196 x 128)"]
    C -->|Active tiles| E["patch_encoder_int8.onnx"]
    D --> F["Mean Pool + action_head_int8.onnx"]
    E --> F
    F --> G["Confidence & OOD Spike Gate"]
    G --> H["QualificationGate (--qualify PASS/FAIL)"]
```

---

## Results

Measured on **Apple M5 Max** (macOS, Metal GPU + ONNX Runtime `1.32.0` C++ SDK) across a 30-frame `224x224` sequential smart-camera clip (`data/sample_clip`, `keyframe_interval=10`):

![Metal GPU Patch Pruning Latency & Pareto Curve](docs/pareto_latency.png)

| Metric | Budget (`budget_spec.json`) | FP32 Baseline (`thr=0.0`) | FP32 Metal-Pruned (`thr=0.05`) | INT8 Baseline (`thr=0.0`) | INT8 Metal-Pruned (`thr=0.05`) |
|---|---:|---:|---:|---:|---:|
| **ONNX Model Size (Enc + Head)** | — | `816 KB` | `816 KB` | `232 KB` (`-72%`) | `232 KB` (`-72%`) |
| **P50 Frame Latency** | — | `6.351 ms` | `0.241 ms` (`26.4x`) | `4.295 ms` | `0.211 ms` (`20.3x`) |
| **P99 Frame Latency (Keyframes)** | $\le$ `35.0 ms` | `7.975 ms` | `7.206 ms` | `4.884 ms` | `5.532 ms` |
| **Mean Pruned Patch Ratio** | — | `0.000` | `0.850` (`85.0%`) | `0.000` | `0.850` (`85.0%`) |
| **Peak RSS Memory** | $\le$ `512.0 MB` | `45.06 MB` | `45.02 MB` | `44.98 MB` | `45.19 MB` |
| **Qualification Gate** | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |

Full threshold sweeps (`0.0`, `0.02`, `0.05`, `0.10`, `0.20`) are exported to `benchmarks/fp32/pareto_ablation.csv` and `benchmarks/int8/pareto_ablation.csv`.

---

## Build & Run

```zsh
# 1. Configure & build (Metal GPU + ONNX Runtime C++ SDK)
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DEDGE_VLA_ENABLE_METAL=ON \
  -DONNXRUNTIME_ROOT=/opt/homebrew/opt/onnxruntime
cmake --build build -j

# 2. Run CTest unit suite (includes CPU-vs-Metal mask parity test)
ctest --test-dir build --output-on-failure

# 3. Generate sample sequential clip & export FP32/INT8 ONNX models
python -m venv .venv && source .venv/bin/activate
pip install torch onnx onnxruntime
python utility/download_sample.py --out data/sample_clip --frames 30
python utility/export_tiny_vision_onnx.py --out-dir data/models

# 4. Run qualification bench
./build/edge_vla_runtime \
  --stream data/sample_clip \
  --model data/models/patch_encoder_int8.onnx \
  --qualify configs/budget_spec.json \
  --diff-threshold 0.05 \
  --keyframe-interval 10

# 5. Run Pareto threshold sweep
python utility/pareto_ablation.py --model data/models/patch_encoder_int8.onnx --out benchmarks/int8
```

---

## Repository Layout

```text
edge-vla-runtime/
├── CMakeLists.txt                   # C++20 (-Wall -Wextra -Wpedantic -Werror), Metal, ORT, CTest
├── docs/pareto_latency.png          # Measured FP32 vs. INT8 temporal pruning charts
├── include/                         # Ring buffer, pruner, VLA runner, telemetry, qualifier headers
├── src/                             # C++20 & Objective-C++ Metal implementations
├── shaders/frame_diff_mask.metal    # Metal kernel for per-patch L1 difference masks
├── configs/budget_spec.json         # PASS/FAIL latency, memory, and accuracy thresholds
├── utility/                         # Sample generator, ONNX exporter, Pareto sweep script
├── tests/                           # GoogleTest CLI, ring buffer, Metal parity & gate suites
└── .github/workflows/ci.yml         # Linux x86_64, ARM64 cross-compile, & macOS Metal CI
```
