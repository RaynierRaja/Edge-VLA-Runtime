# Edge-VLA-Runtime — Task Tracker

Progress checklist across all 4 phases.

---

## Phase 1: C++20 Frame Pipeline & Self-Tests
- [x] **Task 1.1 — Build & Test Skeleton (`CMakeLists.txt`, `tests/`)**
- [x] **Task 1.2 — Sample Sequence Generator (`utility/download_sample.py`)**
- [x] **Task 1.3 — Static Ring Buffer & Frame Streamer (`include/frame_stream.hpp`, `src/frame_stream.cpp`)**
- [x] **Task 1.4 — Phase 1 Self-Tests (`tests/test_runtime.cpp`)**

## Phase 2: Native C++ Vision-Action Baseline Runner
- [x] **Task 2.1 — C++ ONNX Runtime Backend Integration (`CMakeLists.txt`, `include/vla_runner.hpp`)**
- [x] **Task 2.2 — Multi-Frame Patch-Incremental Loop (`src/vla_runner.cpp`, `src/main.cpp`)**
- [x] **Task 2.3 — Telemetry & Peak RSS Tracking (`include/telemetry.hpp`, `src/telemetry.cpp`)**
- [x] **Task 2.4 — FP32 & INT8 ONNX Export (`utility/export_tiny_vision_onnx.py`)**

## Phase 3: Custom Apple Metal GPU Temporal Token Pruning & Static Memory
- [x] **Task 3.1 — Metal Compute Infrastructure (`include/token_pruner.hpp`, `src/token_pruner_metal.mm`)**
- [x] **Task 3.2 — Patch-Similarity Compute Shader (`shaders/frame_diff_mask.metal`)**
- [x] **Task 3.3 — Cached Patch Embeddings in `vla_runner.cpp`**
- [x] **Task 3.4 — CPU-vs-Metal Parity & Speed Tests (`tests/test_runtime.cpp`, `utility/pareto_ablation.py`)**

## Phase 4: Automated Qualification Bench & Uncertainty Guardrails
- [x] **Task 4.1 — Tail Latency & Stage Breakdown (`src/telemetry.cpp`)**
- [x] **Task 4.2 — Confidence & Scene-Spike (OOD) Flagging (`include/qualifier.hpp`, `src/qualifier.cpp`)**
- [x] **Task 4.3 — Automated Qualification Gate (`configs/budget_spec.json`, `src/qualifier.cpp`)**
- [x] **Task 4.4 — Cross-Platform CI (`ubuntu-24.04`, `aarch64`, `macos-15`) & Documentation (`README.md`)**
