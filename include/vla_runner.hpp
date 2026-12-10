#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "frame_stream.hpp"
#include "token_pruner.hpp"

namespace edge_vla {

/// Structured prediction output from a VLM/VLA forward pass.
struct VlaPrediction {
    std::uint64_t frame_index = 0;
    std::string action_label;
    std::string raw_text;
    float mean_token_confidence = 0.0F;
    double vision_ms = 0.0;
    double llm_ms = 0.0;
    bool low_confidence_flag = false;
};

/// Configuration for the C++ inference engine.
struct VlaRunnerConfig {
    std::filesystem::path model_path;
    std::string prompt = "Identify foreground activity and smart-camera scene state.";
    float confidence_threshold = 0.60F;
    std::uint32_t threads = 4;
    bool enable_kv_reuse = true;
};

/// Abstract C++ inference runner interface (llama.cpp / ONNX Runtime / stub).
class IVlaRunner {
public:
    virtual ~IVlaRunner() = default;

    virtual bool load(const VlaRunnerConfig& config) = 0;
    virtual bool infer(const FrameSlot& frame,
                       const PatchMaskResult& patch_mask,
                       VlaPrediction& out_prediction) = 0;
    virtual const char* runtime_name() const noexcept = 0;
};

/// Deterministic offline runner used for CI, smoke tests, and golden baselines
/// when external GGUF/ONNX weights are not mounted.
class DeterministicVlaRunner final : public IVlaRunner {
public:
    bool load(const VlaRunnerConfig& config) override;
    bool infer(const FrameSlot& frame,
               const PatchMaskResult& patch_mask,
               VlaPrediction& out_prediction) override;
    const char* runtime_name() const noexcept override { return "deterministic-stub"; }

private:
    VlaRunnerConfig config_;
    bool loaded_ = false;
};

/// Create the best available C++ runner for `model_path` (ONNX Runtime if
/// compiled and `model_path` is provided, otherwise deterministic baseline).
std::unique_ptr<IVlaRunner> create_vla_runner(
    bool allow_stub_fallback = true,
    const std::filesystem::path& model_path = {});

}  // namespace edge_vla
