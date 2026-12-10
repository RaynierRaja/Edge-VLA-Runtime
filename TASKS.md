# Edge-VLA-Runtime — Detailed Task Tracker

Progress checklist across all 4 phases. Each phase starts with its **Deliverable** (what actually works when the phase finishes) followed by the step-by-step **Task Plan**.

> **Estimated total effort:** ~36–53 hrs pair-coding (or ~62–86 hrs solo).

---

## Phase 1: C++20 Frame Pipeline & Self-Tests
**Estimated effort:** ~6–9 hrs (pair-coding) / ~12–16 hrs (solo)

### Phase 1 Deliverable
A compiling **C++20 project (`CMake` + `CTest`)** that downloads a real sample driving/robotics image sequence into `data/`, streams consecutive camera frames through a **pre-allocated static ring buffer** (zero memory allocations inside the frame loop), and passes automated unit tests verifying frame dimensions, ordering, and memory reuse.

### Detailed Task Plan
- [x] **Task 1.1 — Build & Test Skeleton (`CMakeLists.txt`, `tests/`)**
  - Create `CMakeLists.txt` targeting C++20 (`-Wall -Wextra -Werror`) and enabling `CTest`.
  - Add a minimal `src/main.cpp` CLI skeleton (`--stream`, `--model`, `--qualify`) and a smoke test in `tests/` so `cmake -B build && cmake --build build && ctest --test-dir build` passes on macOS.
- [ ] **Task 1.2 — Sample Sequence Downloader (`utility/download_sample.py`)**
  - Write a small Python script (standard library only) to fetch an open-source multi-frame driving/robotics image clip (e.g., sequential camera frames) into `data/sample_clip/`.
  - Verify frame ordering (`0000.png`, `0001.png`, ...) and consistent resolution.
- [ ] **Task 1.3 — Static Ring Buffer & Frame Streamer (`include/frame_stream.hpp`, `src/frame_stream.cpp`)**
  - Implement a fixed-capacity ring buffer that allocates all frame memory **once upfront** at startup (no `malloc`/`new` per frame).
  - Load sequential images (RGB/RGBA `uint8` -> normalized `float`/half buffer) deterministically and expose frame index, timestamp, and buffer pointers.
- [ ] **Task 1.4 — Phase 1 Self-Tests (`tests/test_frame_stream.cpp`)**
  - Test loading valid sequences, handling missing/corrupt files cleanly (no crashes), wrap-around behavior of the ring buffer, and verifying **zero heap allocations** during frame streaming.

---

## Phase 2: Native C++ VLM / VLA Baseline Runner
**Estimated effort:** ~10–14 hrs (pair-coding) / ~16–22 hrs (solo)

### Phase 2 Deliverable
A working **native C++ VLM/VLA runner** (with no Python in the inference loop) that runs an open-weight quantized vision-language model on `data/sample_clip/`, saves a **golden baseline output file** (predictions + per-frame speed and memory numbers), and logs structured JSON telemetry.

### Detailed Task Plan
- [ ] **Task 2.1 — C++ Inference Backend Integration (`CMakeLists.txt`, `include/vla_runner.hpp`)**
  - Integrate an existing C++ inference engine (e.g., `llama.cpp` vision/multimodal C++ API or `ONNX Runtime` C++ with CoreML/Metal) via CMake.
  - Fetch/convert a small open-weight quantized VLM/VLA model into `data/models/` and verify single-image inference from C++.
- [ ] **Task 2.2 — Multi-Frame Inference Loop (`src/vla_runner.cpp`, `src/main.cpp`)**
  - Connect `frame_stream` -> `vla_runner` to process every frame in a clip sequentially using a consistent prompt (e.g., scene action / hazard / control description).
  - Ensure strict error handling for model load failures, mismatched image sizes, or inference timeouts.
- [ ] **Task 2.3 — Basic Telemetry & Golden Baseline (`include/telemetry.hpp`, `src/telemetry.cpp`)**
  - Record per-frame timing (`preprocess_ms`, `vision_ms`, `llm_ms`, `total_ms`) and peak memory usage (`peak_ram_mb`).
  - Save the unoptimized full-frame outputs and timings as `data/golden_baseline.json` so Phase 3 and Phase 4 have a ground-truth reference.
- [ ] **Task 2.4 — Phase 2 Self-Tests (`tests/test_vla_runner.cpp`)**
  - Add integration tests checking deterministic model initialization, non-empty structured output on a sample frame, and valid JSON telemetry emission.

---

## Phase 3: Custom Apple Metal GPU Temporal Token Pruning & Static Memory
**Estimated effort:** ~12–18 hrs (pair-coding) / ~20–28 hrs (solo)

### Phase 3 Deliverable
A **custom Apple Metal GPU compute pass (`frame_diff_mask.metal`)** integrated into the C++ runtime that compares consecutive frames at the image-patch level, skips or compresses unchanged regions before running the model, eliminates dynamic per-frame allocations, and achieves a measurable **speedup over the Phase 2 golden baseline** while preserving output quality.

### Detailed Task Plan
- [ ] **Task 3.1 — Metal Compute Infrastructure (`include/token_pruner.hpp`, `src/token_pruner_metal.mm`)**
  - Set up Metal device, command queue, compiled `.metallib` pipeline, and shared/unified Apple Silicon buffers (`MTLResourceStorageModeShared`).
  - Keep a clean C++ interface (`token_pruner.hpp`) so the rest of the codebase stays independent of Objective-C++.
- [ ] **Task 3.2 — Patch-Similarity Compute Shader (`shaders/frame_diff_mask.metal`)**
  - Divide each frame into fixed patches (e.g., `14x14` or `16x16` pixels matching the VLM vision encoder) and compute per-patch difference (`L1` / `MSE`) against the previous frame in parallel on the GPU.
  - Output a binary keep/skip mask and active patch indices using an adjustable sensitivity threshold (`--diff-threshold`), plus periodic full-refresh keyframes (`--keyframe-interval`).
- [ ] **Task 3.3 — Pruned Input / Token Path in `vla_runner.cpp`**
  - Feed only changed patches / compressed regions (or reuse cached patch embeddings/crops) into the vision pipeline when frame change is below threshold, falling back cleanly to full-frame on large scene changes.
  - Lock down all scratch buffers at startup so per-frame GPU & CPU allocations stay zero.
- [ ] **Task 3.4 — CPU-vs-Metal Correctness & Speed Tests (`tests/test_token_pruner.cpp`)**
  - Write unit tests comparing the Metal GPU patch-diff mask against a simple CPU reference implementation across identical frames, partially changed frames, and completely new scenes.
  - Benchmark Stage 3 speedup against `data/golden_baseline.json`.

---

## Phase 4: Waymo-Style Qualification Bench & Uncertainty Guardrails
**Estimated effort:** ~8–12 hrs (pair-coding) / ~14–20 hrs (solo)

### Phase 4 Deliverable
A **CI-ready automated qualification mode (`--qualify`)** driven by `configs/budget_spec.json` that replays test sequences, measures **tail latency (`p50 / p95 / p99 / max`)**, memory ceiling, accuracy retention vs. the golden baseline, and low-confidence / out-of-distribution (OOD) flags—exiting with `0 (PASS)` or non-zero `(FAIL)` and printing a clear diagnostic summary.

### Detailed Task Plan
- [ ] **Task 4.1 — Tail Latency & Stage Breakdown (`src/telemetry.cpp`)**
  - Upgrade telemetry to compute `p50`, `p95`, `p99`, and `max` frame latencies across the full clip, plus exact stage percentages (`metal_diff_ms`, `vision_ms`, `llm_ms`), token reduction ratio (`% pruned`), and peak RAM/VRAM.
- [ ] **Task 4.2 — Confidence & Unfamiliar Scene (OOD) Flagging (`include/qualifier.hpp`, `src/qualifier.cpp`)**
  - Extract token log-probabilities / action-confidence scores from the model output and flag frames with low confidence or sudden visual spikes (e.g., >80% patches changed abruptly) so downstream systems never fail silently.
- [ ] **Task 4.3 — Automated Qualification Gate (`configs/budget_spec.json`, `src/qualifier.cpp`)**
  - Define strict pass/fail thresholds in `configs/budget_spec.json` (e.g., `max_p99_latency_ms`, `max_peak_ram_mb`, `min_accuracy_match`, `max_ood_unflagged_rate`).
  - Implement `--qualify` CLI mode that runs the full suite, compares against `golden_baseline.json`, writes `qualification_report.json`, and returns exit code `0` on `PASS` or `1` on `FAIL` with human-readable failure reasons.
- [ ] **Task 4.4 — Final Regression Suite, CI & Documentation (`tests/`, `README.md`)**
  - Add qualification pass/fail tests (verifying that intentionally broken budgets or accuracy drops trigger `FAIL`), polish `README.md` with real observed benchmark numbers, and record final results.
